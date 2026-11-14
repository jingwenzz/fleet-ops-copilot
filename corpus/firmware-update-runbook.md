---
doc_id: firmware-update-runbook
title: Firmware Update Runbook
doc_type: runbook
version: "1.0"
simulation: "All content is fictional simulation data for a portfolio project."
---

# Firmware Update Runbook

## Prechecks

Before a firmware update, confirm each target device has battery above 30 percent or mains power, confirm the firmware image signature is valid, and confirm a rollback image is stored. Devices below the battery threshold are skipped automatically and listed in the update report.

## Update Steps

First stage the firmware image to the gateway. Next the gateway offers the image to devices in small batches. Each device downloads, verifies, installs, and reboots, then reports its new firmware version. A device that does not report within twenty minutes is marked as update timeout.

## Failure Handling

If a device fails verification, it stays on the old firmware and reports error code FW VERIFY FAIL. Do not retry a failed verification more than twice. Escalate to the platform team if more than five percent of a batch fails verification.
