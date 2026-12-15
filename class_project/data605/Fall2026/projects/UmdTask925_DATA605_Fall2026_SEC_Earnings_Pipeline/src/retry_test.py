import time
import luigi

from luigi.scheduler import Scheduler
from luigi.worker import Worker


class FailOnce(luigi.Task):

    def output(self):
        return luigi.LocalTarget("/tmp/luigi_retry_test_success.txt")

    def run(self):

        marker = "/tmp/luigi_retry_test_attempts.txt"

        try:
            with open(marker, "r") as f:
                attempts = int(f.read())
        except FileNotFoundError:
            attempts = 0

        attempts += 1

        with open(marker, "w") as f:
            f.write(str(attempts))

        print(f"Attempt number: {attempts}")

        if attempts == 1:
            raise RuntimeError("Intentional first-attempt failure")

        with self.output().open("w") as f:
            f.write("Task succeeded")


if __name__ == "__main__":

    scheduler = Scheduler()

    worker = Worker(
        scheduler=scheduler,
        keep_alive=False,
        wait_interval=0.5,
        wait_jitter=0
    )

    start = time.time()

    worker.add(FailOnce())

    print("\nFirst worker run:")
    worker.run()

    retry_delay = scheduler._config.retry_delay

    print(f"\nWaiting {retry_delay + 2:.0f} seconds for retry eligibility...")
    time.sleep(retry_delay + 2)

    print("\nSecond worker run:")
    worker.add(FailOnce())
    worker.run()

    attempts = int(open("/tmp/luigi_retry_test_attempts.txt").read())
    output_exists = FailOnce().output().exists()

    print(f"Total attempts: {attempts}")
    print(f"Output file exists: {output_exists}")

    assert attempts == 2
    assert output_exists

    elapsed = time.time() - start

    print(f"\nElapsed time: {elapsed:.2f} seconds")
