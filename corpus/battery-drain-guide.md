---
doc_id: battery-drain-guide
title: Battery Drain Troubleshooting Guide
doc_type: troubleshooting
version: "1.0"
simulation: "All content is fictional simulation data for a portfolio project."
---

# Battery Drain Troubleshooting Guide

## Symptoms

Battery drain means a sensor node loses more than ten percent of battery in a single day, or reaches low battery far earlier than its expected twelve month life.

## Common Causes

The most common cause is a weak signal, which makes the node retry transmissions and spend extra power. The second cause is a reporting interval set below the default ten minutes. The third cause is a failing battery cell that reports a falling voltage curve.

## Diagnosis Steps

First check the node signal strength and distance from the gateway. Second check the configured reporting interval and restore ten minutes if it was lowered. Third compare the battery voltage curve over seven days. If voltage falls steadily even with good signal and a normal interval, replace the battery cell.
