"""Wait for the active V2 run, then execute V3 and comparison in order."""
import argparse
import csv
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path


def progress(root,method):
    path=root/method/f'{method}_summary.csv'
    if path.exists():
        with path.open() as stream:
            row=next(csv.DictReader(stream))
        print(f'{method.upper()}: {row["completed"]}/{row["manifest_videos"]} completed; '
              f'{row["failed"]} failed; {row["pending"]} pending; '
              f'{float(row["total_processing_seconds"])/3600:.2f} processing hours',flush=True)


def free_lock(root):
    with (root/'logs/method_execution.lock').open('a') as lock:
        try:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            fcntl.flock(lock,fcntl.LOCK_UN)
            return True
        except BlockingIOError:
            return False


def child(command,log,root,method=None):
    print('Starting: '+' '.join(command),flush=True)
    with log.open('a') as stream:
        process=subprocess.Popen(command,stdout=stream,stderr=subprocess.STDOUT)
        try:
            last=0.
            while process.poll() is None:
                if time.monotonic()-last>=50:
                    if method:
                        progress(root,method)
                    else:
                        print('Comparison running; status and figures are being written.',flush=True)
                    last=time.monotonic()
                time.sleep(5)
            if process.returncode:
                raise RuntimeError(f'Command exited {process.returncode}; inspect {log}')
        except BaseException:
            if process.poll() is None:
                process.terminate()
                process.wait()
            raise


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--experiment',type=Path,default=Path('artifacts/ev9v_full_v2_v3_comparison'))
    args=p.parse_args(); root=args.experiment
    marker=root/'v2/run_complete.json'
    last=0.
    while not marker.exists() or not free_lock(root):
        if time.monotonic()-last>=50:
            progress(root,'v2'); last=time.monotonic()
        if not marker.exists() and free_lock(root):
            raise RuntimeError('V2 stopped before full accounting; resume V2 before continuing')
        time.sleep(5)
    complete=json.loads(marker.read_text())
    assert complete['pending']==0 and complete['manifest_videos']==5138
    progress(root,'v2')
    child([sys.executable,'scripts/run_fastsam_full.py','--experiment',str(root),'--method','v3','--resume'],
          root/'logs/v3_console.log',root,'v3')
    progress(root,'v3')
    child([sys.executable,'scripts/compare_ev9v_full.py','--experiment',str(root)],
          root/'logs/comparison_console.log',root)
    print('BOTH METHODS AND COMPARISON FINISHED',flush=True)
    print((root/'comparison/final_accounting.json').read_text(),flush=True)


if __name__=='__main__':
    main()
