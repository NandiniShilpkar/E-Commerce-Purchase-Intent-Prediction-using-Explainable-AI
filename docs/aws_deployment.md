# AWS Deployment

1. Create an ECR repository for `purchase-intent-api`.
2. Build and push: `docker build -f docker/Dockerfile.api -t <account>.dkr.ecr.<region>.amazonaws.com/purchase-intent-api:1.0 .`
3. Authenticate: `aws ecr get-login-password --region <region> | docker login --username AWS --password-stdin <account>.dkr.ecr.<region>.amazonaws.com`
4. Push: `docker push <account>.dkr.ecr.<region>.amazonaws.com/purchase-intent-api:1.0`
5. Create an ECS task definition using port 8000 and `/health` as a container health check.
6. Deploy through ECS Fargate or EC2 and place an Application Load Balancer in front.
7. Deploy the Streamlit dashboard as a second service or container on port 8501; configure it to call the API service URL.
8. Store AWS region, repository, cluster, and service names as GitHub Actions secrets before enabling automated deployment.
