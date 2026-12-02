"""app/services/aws.py — Shared boto3 client factory for Bedrock services.

Clients are cached per (service, region). Credentials come from the standard AWS chain
(env vars, ~/.aws profile via AWS_PROFILE, SSO, or an IAM role in ECS/EC2/Lambda).
"""
from __future__ import annotations

from functools import lru_cache

from app.config import get_settings


@lru_cache()
def get_client(service: str):
    """service: 'bedrock-runtime' | 'bedrock-agent-runtime' | 'bedrock-agent' | 'bedrock' | 's3'."""
    import boto3
    from botocore.config import Config

    settings = get_settings()
    session = boto3.Session(profile_name=settings.aws_profile) if settings.aws_profile else boto3.Session()
    return session.client(
        service,
        region_name=settings.aws_region,
        config=Config(retries={"max_attempts": 4, "mode": "adaptive"}, read_timeout=60),
    )
