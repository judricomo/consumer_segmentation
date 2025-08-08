# CI/CD Workflows Documentation

## Overview

The Beer Customer Segmentation project uses separated CI (Continuous Integration) and CD (Continuous Deployment) workflows to provide better control, security, and flexibility in the development and deployment process.

## Workflow Separation Benefits

### ✅ **Why Separate CI from CD?**

1. **Different Triggers**: CI runs on every push/PR, CD only on successful CI completion
2. **Different Permissions**: CI needs code access, CD needs deployment credentials
3. **Different Teams**: Developers focus on CI, DevOps/SRE teams manage CD
4. **Better Security**: Production deployment secrets isolated from general CI
5. **Flexibility**: Can deploy specific versions without re-running all tests
6. **Faster Feedback**: CI failures don't trigger unnecessary deployment jobs

## Continuous Integration (CI) - `ci.yml`

### 🔍 **Purpose**
Ensures code quality, runs tests, and validates changes before they can be deployed.

### 🚀 **Triggers**
- Push to `main`, `develop`, or `feature/*` branches
- Pull requests to `main` or `develop`

### 🛠 **Jobs**

#### 1. **Code Quality Checks**
- Import sorting (isort)
- Code formatting (black)
- Linting (flake8)
- Type checking (mypy)
- Security scanning (bandit)

#### 2. **Unit Tests**
- Multi-version Python testing (3.8, 3.9, 3.10)
- Code coverage reporting
- Codecov integration
- Coverage threshold enforcement (70%)

#### 3. **Integration Tests**
- API endpoint testing
- Database integration
- Service dependencies
- End-to-end workflows

#### 4. **Security Scanning**
- Snyk vulnerability detection
- Trivy filesystem scanning
- SARIF report generation
- GitHub Code Scanning integration

#### 5. **SonarCloud Analysis**
- Code quality metrics
- Technical debt analysis
- Code duplication detection
- Security hotspots

#### 6. **Docker Build Test**
- Container build validation
- Basic smoke tests
- Image security scanning

#### 7. **Dependency & Config Validation**
- Safety vulnerability checks
- YAML configuration validation
- Kubernetes manifest validation

### 📊 **Artifacts Generated**
- Coverage reports
- Security scan results
- Test artifacts
- Build logs

## Continuous Deployment (CD) - `cd.yml`

### 🚀 **Purpose**
Deploys validated code to different environments with proper gates and validations.

### 🔄 **Triggers**
- Successful completion of CI workflow on `main` branch
- Git tags (for releases)
- Manual workflow dispatch (emergency deployments)

### 🌐 **Deployment Environments**

#### 1. **Development Environment**
- **Trigger**: Every successful CI on `main`
- **Purpose**: Latest features for internal testing
- **Validation**: Basic smoke tests
- **Auto-deploy**: Yes

#### 2. **Staging Environment**
- **Trigger**: Git tags or manual dispatch
- **Purpose**: Pre-production testing
- **Validation**: Full integration tests + performance tests
- **Auto-deploy**: Yes (with dependencies)

#### 3. **Production Environment**
- **Trigger**: Git tags or manual approval
- **Purpose**: Live customer-facing environment
- **Validation**: Canary deployment + extensive health checks
- **Auto-deploy**: Manual approval required
- **Rollback**: Automated on failure

### 🔧 **Deployment Features**

#### **Security**
- Image signing with Cosign
- Container vulnerability scanning
- Secret management
- Environment-specific credentials

#### **Blue/Green Deployment**
- Zero-downtime deployments
- Automatic rollback on failure
- Traffic switching capabilities
- Health check validation

#### **Monitoring & Observability**
- Deployment backup creation
- Performance baseline validation
- Monitoring dashboard updates
- Alert rule configuration

#### **Notifications**
- Slack integration for deployment status
- GitHub releases for production deployments
- Emergency rollback alerts
- Deployment summaries

## Environment Configuration

### **GitHub Environments**

```yaml
environments:
  development:
    protection_rules: none
    secrets:
      - GCP_SA_KEY
      - SLACK_WEBHOOK_CD
  
  staging:
    protection_rules: none
    secrets:
      - GCP_SA_KEY
      - SLACK_WEBHOOK_CD
  
  production:
    protection_rules:
      - required_reviewers: ["devops-team"]
      - wait_timer: 5 # minutes
    secrets:
      - GCP_SA_KEY
      - BACKUP_BUCKET
      - SLACK_WEBHOOK_CD
      - SLACK_WEBHOOK_ALERTS
  
  production-rollback:
    protection_rules:
      - required_reviewers: ["sre-team"]
```

### **Required Secrets**

#### **CI Secrets**
- `SNYK_TOKEN`: For security vulnerability scanning
- `SONAR_TOKEN`: For SonarCloud analysis
- `SLACK_WEBHOOK_CI`: For CI notifications

#### **CD Secrets**
- `GCP_PROJECT_ID`: Google Cloud project identifier
- `GCP_SA_KEY`: Service account key for deployments
- `COSIGN_PRIVATE_KEY`: For container image signing
- `COSIGN_PASSWORD`: Cosign key password
- `BACKUP_BUCKET`: GCS bucket for deployment backups
- `SLACK_WEBHOOK_CD`: Deployment notifications
- `SLACK_WEBHOOK_ALERTS`: Emergency alerts

## Workflow Dependencies

```mermaid
graph TD
    A[Code Push/PR] --> B[CI Workflow]
    B --> C{CI Success?}
    C -->|Yes| D[CD Workflow Triggered]
    C -->|No| E[Block Deployment]
    
    D --> F[Build & Push Image]
    F --> G[Deploy to Dev]
    G --> H{Dev Tests Pass?}
    H -->|Yes| I[Deploy to Staging]
    H -->|No| J[Stop Pipeline]
    
    I --> K{Integration Tests Pass?}
    K -->|Yes| L[Deploy to Production]
    K -->|No| M[Manual Investigation]
    
    L --> N{Production Health Check?}
    N -->|Yes| O[Deployment Complete]
    N -->|No| P[Automatic Rollback]
```

## Manual Operations

### **Emergency Deployment**
```bash
# Trigger manual deployment
gh workflow run cd.yml -f environment=production -f force_deploy=true
```

### **Rollback Production**
```bash
# Emergency rollback
kubectl rollout undo deployment/beer-segmentation-api-prod -n beer-segmentation-prod
```

### **Check Deployment Status**
```bash
# Monitor deployment
kubectl rollout status deployment/beer-segmentation-api-prod -n beer-segmentation-prod
```

## Best Practices

### **For Developers**
1. ✅ Ensure CI passes before requesting reviews
2. ✅ Write comprehensive tests for new features
3. ✅ Update documentation with changes
4. ✅ Follow code formatting standards

### **For DevOps/SRE**
1. ✅ Monitor deployment pipelines actively
2. ✅ Validate environment configurations regularly
3. ✅ Update secrets and credentials as needed
4. ✅ Review and approve production deployments promptly

### **For Release Management**
1. ✅ Use semantic versioning for tags
2. ✅ Test in staging before production
3. ✅ Communicate deployment schedules
4. ✅ Have rollback plans ready

## Troubleshooting

### **Common CI Issues**
- **Test Failures**: Check logs, fix tests, re-run
- **Coverage Below Threshold**: Add tests for uncovered code
- **Security Vulnerabilities**: Update dependencies, review code
- **Linting Errors**: Run `black` and `isort` locally

### **Common CD Issues**
- **Image Build Failures**: Check Dockerfile, dependencies
- **Deployment Timeouts**: Verify resource limits, pod health
- **Health Check Failures**: Review application startup, configuration
- **Permission Errors**: Validate service account roles

### **Emergency Procedures**
1. **Production Down**: Trigger immediate rollback
2. **Security Breach**: Disable pipeline, investigate
3. **Data Loss**: Restore from backup, assess impact
4. **Service Degradation**: Scale resources, monitor metrics

## Monitoring and Alerting

### **Key Metrics**
- CI/CD pipeline success rate
- Deployment frequency
- Lead time for changes
- Mean time to recovery (MTTR)

### **Alert Conditions**
- CI failure rate > 10%
- Deployment taking > 15 minutes
- Production health check failures
- Security scan critical findings

---

*This documentation is maintained by the DevOps team. For questions or issues, contact #devops-support* 