"""Child process for generated programs: stdin JSON in, stdout JSON out.

Started with `python -I` and a minimal environment. Limits address space and
CPU time, and gives each transform call its own alarm.
"""
import json
import signal
import sys


def main():
    request = json.loads(sys.stdin.read())
    seconds = float(request['seconds'])
    try:
        import resource
        limit = int(request['memory_mb'])*1024*1024
        resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
        cpu = int(seconds*len(request['inputs'])) + 3
        resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu+1))
    except (ImportError, ValueError, OSError):
        pass
    import copy
    import numpy as np

    def timeout(signum, frame):
        raise TimeoutError('transform exceeded its time limit')

    signal.signal(signal.SIGALRM, timeout)
    namespace = {'np': np, 'numpy': np, '__name__': 'arc_program'}
    stdout = sys.stdout
    sys.stdout = open('/dev/null', 'w')  # programs may print; keep our channel clean
    results = []
    try:
        signal.setitimer(signal.ITIMER_REAL, max(seconds, 2.0))
        exec(compile(request['code'], 'program.py', 'exec'), namespace)
        signal.setitimer(signal.ITIMER_REAL, 0)
        transform = namespace.get('transform')
        if not callable(transform):
            raise NameError('no transform function defined')
    except BaseException as error:
        signal.setitimer(signal.ITIMER_REAL, 0)
        results = [{'error': f'{type(error).__name__}: {error}'} for _ in request['inputs']]
        transform = None
    if transform is not None:
        for grid in request['inputs']:
            try:
                signal.setitimer(signal.ITIMER_REAL, seconds)
                output = transform(copy.deepcopy(grid))
                signal.setitimer(signal.ITIMER_REAL, 0)
                array = np.asarray(output)
                if array.dtype.kind == 'f' and array.size and np.all(np.isfinite(array)) \
                        and np.all(array == np.round(array)):
                    array = array.astype(int)
                if array.ndim != 2 or array.dtype.kind not in 'iub':
                    raise ValueError(f'output must be a 2-D integer grid, got shape {array.shape} '
                                     f'and dtype {array.dtype}')
                results.append({'grid': [[int(x) for x in row] for row in array.tolist()]})
            except BaseException as error:
                signal.setitimer(signal.ITIMER_REAL, 0)
                results.append({'error': f'{type(error).__name__}: {str(error)[:500]}'})
    sys.stdout = stdout
    print(json.dumps(results), flush=True)


if __name__ == '__main__':
    main()
