"""Preview current Webots results; use --publish to opt into Adafruit IO."""
import argparse
import json
import math
import os
import re
import sys
import threading
from contextlib import contextmanager
from pathlib import Path
import time

RESULTS_PATH = Path(__file__).resolve().parent / 'world/recordings/latest_detection.json'
deer_count_cur_session = 0
avg_confidence_cur_session = None


def set_avg_confidence_cur_session(confidence):
    global avg_confidence_cur_session
    avg_confidence_cur_session = confidence


def set_deer_count_cur_session(count):
    global deer_count_cur_session
    deer_count_cur_session = count


def read_snapshot(path, now):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict):
        raise ValueError('Expected a results object')
    count, confidence = data['deer_count'], data['average_confidence']
    if type(count) is not int or count < 0:
        raise ValueError('Invalid deer count')
    for key in ('timestamp', 'simulation_time_s'):
        if type(data[key]) not in (int, float) or not math.isfinite(data[key]):
            raise ValueError('Invalid timestamp')
    if not 0 <= now - data['timestamp'] <= 30:
        raise ValueError('Results are stale or dated in the future')
    if confidence is not None and (type(confidence) not in (int, float)
                                   or not math.isfinite(confidence)
                                   or not 0 <= confidence <= 1):
        raise ValueError('Invalid confidence')
    if not isinstance(data['detection_mode'], str):
        raise ValueError('Invalid backend')
    return data


class DashboardConsumer:
    def __init__(self, client=None, count_feed='deer-count', confidence_feed='avg-confidence',
                 alert_feed='alert-status', threshold_feed='deer-threshold'):
        self.client = client
        self.count_feed = count_feed
        self.confidence_feed = confidence_feed
        self.alert_feed = alert_feed
        self.threshold_feed = threshold_feed
        self.last_snapshot = None
        self.next_publish = 0.0

    def update(self, snapshot, monotonic_now):
        if snapshot == self.last_snapshot:
            return False
        set_deer_count_cur_session(snapshot['deer_count'])
        set_avg_confidence_cur_session(snapshot['average_confidence'])
        confidence = snapshot['average_confidence']
        value = 'N/A' if confidence is None else confidence
        if self.client is None:
            print(f"[preview] {snapshot['detection_mode']}: deer={snapshot['deer_count']}, "
                  f"confidence={value}", flush=True)
            self.last_snapshot = snapshot
            return True
        if monotonic_now < self.next_publish:
            return False
        self.next_publish = monotonic_now + 15.0
        threshold = None
        try:
            threshold = float(self.client.receive(self.threshold_feed).value)
            if not math.isfinite(threshold) or threshold < 0:
                raise ValueError('Invalid threshold')
        except Exception as error:
            threshold = None
            report_feed_error('read', self.threshold_feed, error)
            print('[dashboard] Alert skipped: set a numeric threshold in that feed.', flush=True)
        values = [(self.count_feed, snapshot['deer_count']),
                  (self.confidence_feed, value)]
        if threshold is not None:
            status = ('Warning: Excessive deer count'
                      if snapshot['deer_count'] >= threshold else 'Normal')
            values.append((self.alert_feed, status))
        succeeded = True
        for feed, feed_value in values:
            try:
                self.client.send_data(feed, feed_value)
            except Exception as error:
                report_feed_error('write', feed, error)
                succeeded = False
            else:
                print(f'[dashboard] Sent {feed}: {feed_value}', flush=True)
        if succeeded:
            self.last_snapshot = snapshot
        return succeeded


def report_feed_error(operation, feed, error):
    # Adafruit's RequestError embeds response text; extract only the status code.
    match = re.match(r'Adafruit IO request failed: (\d{3})\b', str(error))
    code = match.group(1) if match else None
    hints = {
        '400': 'Check the feed key and submitted value.',
        '401': 'Check AIO_USERNAME and AIO_KEY.',
        '403': 'Check account access and feed permissions.',
        '404': 'Feed or data not found; check the exact feed key and add an initial value.',
        '429': 'Rate limited; stop other publishers and retry later.',
    }
    reason = f'HTTP {code}' if code else type(error).__name__
    hint = hints.get(code, 'Check connectivity and feed configuration; retrying next interval.')
    if isinstance(error, (ValueError, TypeError, AttributeError)):
        hint = 'Feed value must be a finite, non-negative number.'
    print(f'[dashboard] Cannot {operation} feed {feed!r}: {reason}. {hint}', flush=True)


@contextmanager
def publisher_lock(results_path):
    """One publisher per results file, including manually launched consumers."""
    path = Path(results_path).resolve().with_suffix('.publish.lock')
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('a+b') as lock:
        if os.name == 'nt':
            import msvcrt
            lock.write(b'0')
            lock.flush()
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError('A dashboard publisher is already running.') from None
        else:
            import fcntl
            try:
                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                raise RuntimeError('A dashboard publisher is already running.') from None
        try:
            yield
        finally:
            if os.name == 'nt':
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
            # Closing the file releases POSIX locks, even after process termination.


def watch_parent():
    """The startup controller owns stdin; EOF means it exited or reloaded."""
    sys.stdin.buffer.read()
    os._exit(0)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--publish', action='store_true')
    parser.add_argument('--managed', action='store_true', help=argparse.SUPPRESS)
    parser.add_argument('--once', action='store_true', help='Read once and exit')
    parser.add_argument('--results', type=Path, default=RESULTS_PATH)
    for name, default in [('count', 'deer-count'), ('confidence', 'avg-confidence'),
                          ('alert', 'alert-status'), ('threshold', 'deer-threshold')]:
        parser.add_argument(f'--{name}-feed', default=default)
    args = parser.parse_args()
    if args.managed:
        threading.Thread(target=watch_parent, daemon=True).start()
    if args.publish:
        try:
            with publisher_lock(args.results):
                run_consumer(args, parser)
        except (OSError, RuntimeError) as error:
            print(f'[dashboard] Publisher could not start: {type(error).__name__}. '
                  'Check file permissions or stop the other publisher.', flush=True)
    else:
        run_consumer(args, parser)


def run_consumer(args, parser):
    client = None
    if args.publish:
        username, key = os.environ.get('AIO_USERNAME'), os.environ.get('AIO_KEY')
        if not username or not key:
            parser.error('--publish requires AIO_USERNAME and AIO_KEY')
        from Adafruit_IO import Client
        client = Client(username, key)
    consumer = DashboardConsumer(client, args.count_feed, args.confidence_feed,
                                 args.alert_feed, args.threshold_feed)
    waiting = False
    try:
        while True:
            try:
                snapshot = read_snapshot(args.results, time.time())
            except (OSError, ValueError, KeyError, TypeError) as error:
                if not waiting:
                    if isinstance(error, FileNotFoundError):
                        reason = 'No results file yet; run the tracker and press T for RGB.'
                    elif isinstance(error, ValueError) and str(error).startswith('Results are stale'):
                        reason = 'Results are over 30s old (or future-dated); resume RGB detection in Webots.'
                    else:
                        reason = 'Results file is unreadable or invalid; waiting for the next update.'
                    print(f'[dashboard] {reason}', flush=True)
                waiting = True
            else:
                waiting = False
                consumer.update(snapshot, time.monotonic())
            if args.once:
                break
            time.sleep(1)
    except KeyboardInterrupt:
        pass


if __name__ == '__main__':
    main()
