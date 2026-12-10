"""Run the test suite on a throwaway AWS EC2 instance and print the result.

    uv run --with boto3 scripts/aws_test.py                       # c7i.large, CPU tests (~5 min, a few cents)
    uv run --with boto3 scripts/aws_test.py --quick                # pytest only
    AWS_PROFILE=apr0t0 uv run --with boto3 scripts/aws_test.py --region us-west-2

Sign in first (any of): ``aws login`` / ``aws configure sso`` / ``aws configure`` (the script uses the normal boto3
credential chain; set AWS_PROFILE to pick a profile).

What it does, with no SSH, no inbound ports and no IAM role on the instance:
  1. tars this repo (git-tracked + untracked-not-ignored files) and uploads it to s3://rlcap-ci-<account>-<region>/
  2. launches Ubuntu 24.04 with user-data that downloads the tarball and your local robot-learning src (for the
     integration tests) by presigned URL, installs uv, runs scripts/test_everything.sh (every stage: unit tests,
     robot-learning integration, all extras, every CLI command, LeRobot export), uploads the logs, powers off
  3. the instance terminates itself on power-off (and after ``--max-minutes`` regardless)
  4. this script polls S3 for the result, prints the log tail, and exits with pytest's exit code
"""

from __future__ import annotations

import argparse
import io
import subprocess
import sys
import tarfile
import time
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
AMI_PARAM = "/aws/service/canonical/ubuntu/server/24.04/stable/current/{arch}/hvm/ebs-gp3/ami-id"


def repo_tarball() -> bytes:
    try:
        files = subprocess.run(["git", "ls-files", "-co", "--exclude-standard"], cwd=ROOT, check=True,
                               capture_output=True, text=True).stdout.split()
    except (subprocess.CalledProcessError, FileNotFoundError):
        files = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*") if p.is_file()
                 and not any(s in p.parts for s in (".git", ".venv", "__pycache__", "runs", "data"))]
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for f in files:
            if (ROOT / f).is_file():
                tar.add(ROOT / f, arcname=f"rlcap/{f}")
    return buf.getvalue()


USER_DATA = """#!/bin/bash
set -x
shutdown -h +{max_minutes}                       # hard stop, whatever happens below
export HOME=/root
cd /root
LOG=/root/test.log
{{
  echo "== instance $(nproc) cpus $(date -u)"
  curl -fsSL -o code.tgz '{code_url}' && tar xzf code.tgz
  if [ -n '{rl_url}' ]; then
    mkdir -p /root/robot-learning && curl -fsSL '{rl_url}' | tar xz -C /root/robot-learning
  else
    git clone --depth 1 https://github.com/aPR0T0/robot-learning.git /root/robot-learning
  fi
  curl -LsSf https://astral.sh/uv/install.sh | sh
  export PATH=/root/.local/bin:$PATH
  cd /root/rlcap
  RLCAP_TEST_WORK=/root/work scripts/{runner} /root/robot-learning
  echo "PYTEST_EXIT=$?"
}} > $LOG 2>&1
tar czf /root/logs.tgz -C /root/work logs 2>/dev/null
curl -fsS -X PUT -T /root/logs.tgz '{logs_url}' || true
curl -fsS -X PUT -T $LOG '{log_url}'
grep -E "^(STAGE|PYTEST_EXIT)" $LOG | sed 's/^/RLCAP| /' > /dev/console
shutdown -h now
"""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--region", default=None, help="default: the profile's region, else us-east-1")
    ap.add_argument("--instance-type", default="c7i.large")
    ap.add_argument("--arch", default=None, help="amd64 | arm64 (default: from the instance type)")
    ap.add_argument("--max-minutes", type=int, default=60)
    ap.add_argument("--bucket", default=None)
    ap.add_argument("--subnet", default=None, help="a subnet with internet access (default VPC otherwise)")
    ap.add_argument("--keep-bucket-objects", action="store_true")
    ap.add_argument("--robot-learning", default=str(Path.home() / "robot-learning"),
                    help="local robot-learning checkout to ship (src/vlalab + configs), so unpushed work is tested; "
                         "'github' clones aPR0T0/robot-learning main instead")
    ap.add_argument("--quick", action="store_true", help="pytest only (skip extras, CLI, LeRobot stages)")
    a = ap.parse_args()

    import boto3

    sess = boto3.Session(region_name=a.region)
    region = sess.region_name or "us-east-1"
    sts, s3, ec2, ssm = (sess.client(s, region_name=region) for s in ("sts", "s3", "ec2", "ssm"))
    ident = sts.get_caller_identity()
    print(f"AWS account {ident['Account']} as {ident['Arn'].split('/')[-1]}, region {region}")

    bucket = a.bucket or f"rlcap-ci-{ident['Account']}-{region}"
    try:
        s3.head_bucket(Bucket=bucket)
    except s3.exceptions.ClientError:
        kw = {} if region == "us-east-1" else {"CreateBucketConfiguration": {"LocationConstraint": region}}
        s3.create_bucket(Bucket=bucket, **kw)
        s3.put_public_access_block(Bucket=bucket, PublicAccessBlockConfiguration={
            "BlockPublicAcls": True, "IgnorePublicAcls": True, "BlockPublicPolicy": True,
            "RestrictPublicBuckets": True})
        s3.put_bucket_lifecycle_configuration(Bucket=bucket, LifecycleConfiguration={"Rules": [
            {"ID": "expire-ci", "Status": "Enabled", "Filter": {"Prefix": "runs/"}, "Expiration": {"Days": 7}}]})
        print(f"created bucket {bucket} (private, objects expire after 7 days)")

    run = time.strftime("%Y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:6]
    prefix = f"runs/{run}"
    s3.put_object(Bucket=bucket, Key=f"{prefix}/code.tgz", Body=repo_tarball())
    rl = Path(a.robot_learning).expanduser()
    ship_rl = a.robot_learning != "github" and (rl / "src" / "vlalab").exists()
    if ship_rl:
        buf = io.BytesIO()
        with tarfile.open(fileobj=buf, mode="w:gz") as tar:
            for sub in ("src/vlalab", "configs/robots"):
                tar.add(rl / sub, arcname=sub, filter=lambda ti: None if "__pycache__" in ti.name else ti)
        s3.put_object(Bucket=bucket, Key=f"{prefix}/robot_learning.tgz", Body=buf.getvalue())
    url = lambda method, key, exp=3600 * 3: s3.generate_presigned_url(  # noqa: E731
        method, Params={"Bucket": bucket, "Key": f"{prefix}/{key}"}, ExpiresIn=exp)
    ud = USER_DATA.format(max_minutes=a.max_minutes, code_url=url("get_object", "code.tgz"),
                          rl_url=url("get_object", "robot_learning.tgz") if ship_rl else "",
                          runner="quick_test.sh" if a.quick else "test_everything.sh",
                          log_url=url("put_object", "test.log"), logs_url=url("put_object", "logs.tgz"))

    arch = a.arch or ("arm64" if a.instance_type.split(".")[0].endswith("g") and not a.instance_type.startswith("g")
                      else "amd64")
    ami = ssm.get_parameter(Name=AMI_PARAM.format(arch=arch))["Parameter"]["Value"]
    net = {"SubnetId": a.subnet} if a.subnet else {}
    inst = ec2.run_instances(
        ImageId=ami, InstanceType=a.instance_type, MinCount=1, MaxCount=1, UserData=ud,
        InstanceInitiatedShutdownBehavior="terminate",
        BlockDeviceMappings=[{"DeviceName": "/dev/sda1", "Ebs": {"VolumeSize": 40, "VolumeType": "gp3",
                                                                  "DeleteOnTermination": True}}],
        MetadataOptions={"HttpTokens": "required"},
        TagSpecifications=[{"ResourceType": "instance", "Tags": [{"Key": "Name", "Value": f"rlcap-ci-{run}"},
                                                                 {"Key": "rlcap-ci", "Value": run}]}],
        **net,
    )["Instances"][0]
    iid = inst["InstanceId"]
    print(f"launched {iid} ({a.instance_type}, {ami}); results -> s3://{bucket}/{prefix}/")

    t0 = time.time()
    try:
        while time.time() - t0 < a.max_minutes * 60 + 120:
            try:
                body = s3.get_object(Bucket=bucket, Key=f"{prefix}/test.log")["Body"].read().decode(errors="replace")
                break
            except s3.exceptions.NoSuchKey:
                st = ec2.describe_instances(InstanceIds=[iid])["Reservations"][0]["Instances"][0]["State"]["Name"]
                print(f"  {int(time.time() - t0):4d}s instance {st}", flush=True)
                if st in ("terminated", "shutting-down") and time.time() - t0 > 120:
                    time.sleep(15)
                    try:
                        body = s3.get_object(Bucket=bucket, Key=f"{prefix}/test.log")["Body"].read().decode()
                        break
                    except s3.exceptions.NoSuchKey:
                        print("instance ended without uploading a log")
                        return 2
                time.sleep(20)
        else:
            print("timed out waiting for the result")
            return 2
    finally:
        try:
            ec2.terminate_instances(InstanceIds=[iid])
        except Exception as e:  # noqa: BLE001
            print("terminate:", e)
    print("\n".join(body.splitlines()[-60:]))
    code = next((int(l.split("=")[1]) for l in body.splitlines() if l.startswith("PYTEST_EXIT=")), 2)
    print(f"\npytest exit code {code}; full log: s3://{bucket}/{prefix}/test.log")
    if not a.keep_bucket_objects:
        s3.delete_object(Bucket=bucket, Key=f"{prefix}/code.tgz")
    return code


if __name__ == "__main__":
    sys.exit(main())
