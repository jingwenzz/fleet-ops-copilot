---
doc_id: sensor-node-manual
title: Sensor Node Manual
doc_type: manual
version: "1.0"
simulation: "All content is fictional simulation data for a portfolio project."
---

# Sensor Node Manual

## Overview

A sensor node measures temperature and humidity and sends readings to a gateway every ten minutes. Sensor nodes are battery powered and are fictional simulation devices.

## Battery Behaviour

A healthy node reports battery between 80 and 100 percent after a fresh install. Battery below 20 percent triggers a low battery warning. Battery below 5 percent puts the node into conservation mode, where it reports once per hour. Replace the battery with a CR2477 cell when the level stays below 20 percent for more than a day.

## Status States

A node can be in one of four states: active, idle, low battery, or unreachable. Unreachable means the gateway has not heard from the node for more than thirty minutes. An unreachable node should first be checked for battery and distance from the gateway.

## Pairing

To pair a node, press its side button once so the LED blinks blue, then confirm the node in the console within two minutes. A node that does not appear within two minutes is out of range or has a depleted battery.
