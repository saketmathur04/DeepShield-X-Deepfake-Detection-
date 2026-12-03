#!/usr/bin/env bash
set -euo pipefail

# One-shot EC2 Ubuntu 22.04 setup for DeepShield-X
# Usage:
#   bash deploy/ec2_setup.sh <S3_BUCKET_NAME> [SQS_QUEUE_URL] [AWS_REGION]

S3_BUCKET="${1:-}"
SQS_URL="${2:-}"
REGION="${3:-ap-south-1}"

echo "[1/4] Installing Docker, Docker Compose plugin, and AWS CLI..."
sudo apt-get update -y
sudo apt-get install -y ca-certificates curl gnupg unzip
sudo install -m 0755 -d /etc/apt/keyrings
curl -fsSL https://download.docker.com/linux/ubuntu/gpg | sudo gpg --dearmor -o /etc/apt/keyrings/docker.gpg
sudo chmod a+r /etc/apt/keyrings/docker.gpg
echo \
  "deb [arch=$(dpkg --print-architecture) signed-by=/etc/apt/keyrings/docker.gpg] https://download.docker.com/linux/ubuntu \
  $(. /etc/os-release && echo "$VERSION_CODENAME") stable" | \
  sudo tee /etc/apt/sources.list.d/docker.list > /dev/null
sudo apt-get update -y
sudo apt-get install -y docker-ce docker-ce-cli containerd.io docker-compose-plugin

if ! command -v aws >/dev/null 2>&1; then
  curl -s "https://awscli.amazonaws.com/awscli-exe-linux-x86_64.zip" -o "/tmp/awscliv2.zip"
  unzip -q /tmp/awscliv2.zip -d /tmp
  sudo /tmp/aws/install
  rm -rf /tmp/aws /tmp/awscliv2.zip
fi

if [ -n "$S3_BUCKET" ]; then
  echo "[2/4] Syncing model checkpoints from s3://${S3_BUCKET}/checkpoints ..."
  mkdir -p Research/experiments/checkpoints
  aws s3 sync "s3://${S3_BUCKET}/checkpoints" Research/experiments/checkpoints --region "$REGION"
else
  echo "[2/4] Skipping S3 sync (no bucket argument provided)."
fi

echo "[3/4] Writing .env configuration..."
cat > .env <<EOF
AWS_REGION=${REGION}
DEEPSHIELD_S3_BUCKET=${S3_BUCKET}
DEEPSHIELD_SQS_QUEUE_URL=${SQS_URL}
EOF

echo "[4/4] Building and starting DeepShield-X containers..."
sudo docker compose up -d --build
echo "Done! App should be live on http://$(curl -s http://169.254.169.254/latest/meta-data/public-ipv4 || echo 'localhost')/"
