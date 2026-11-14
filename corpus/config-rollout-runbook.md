---
doc_id: config-rollout-runbook
title: Configuration Rollout Runbook
doc_type: runbook
version: "1.0"
simulation: "All content is fictional simulation data for a portfolio project."
---

# Configuration Rollout Runbook

## Prechecks

Before starting a configuration rollout, confirm the target device group is listed, confirm no other rollout is active for the same group, and confirm at least 90 percent of target devices were seen in the last hour. Do not start a rollout during a maintenance freeze.

## Rollout Steps

First create the rollout with the new configuration version. Next apply it to a canary group of five percent of devices. Then wait fifteen minutes and check the canary error rate. If the canary is healthy, expand to fifty percent, wait fifteen minutes again, and then expand to all devices. Mark the rollout complete only after every device reports the new version.

## Rollback

To roll back, select the previous configuration version and start a rollback rollout to the same device group. Rollback follows the same canary steps. A rollout is considered failed if more than ten percent of devices report an error after an expansion step, and a failed rollout must be rolled back before a new attempt.
