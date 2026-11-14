---
doc_id: failed-rollout-guide
title: Failed Rollout Troubleshooting Guide
doc_type: troubleshooting
version: "1.0"
simulation: "All content is fictional simulation data for a portfolio project."
---

# Failed Rollout Troubleshooting Guide

## Symptoms

A failed rollout means more than ten percent of target devices report an error after an expansion step, or the rollout stays in the canary phase for more than one hour without progress.

## Diagnosis Steps

First open the rollout status and note the phase, the succeeded count, and the failed count. Second read the error reported by failed devices. A configuration rejected error usually means the new configuration value is out of range for that device model. Third stop any further expansion. Fourth start a rollback to the previous configuration version following the configuration rollout runbook.

## Prevention

Always run the canary step, never skip the fifteen minute canary wait, and validate a new configuration on one device of each target model before creating the rollout.
