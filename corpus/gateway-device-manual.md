---
doc_id: gateway-device-manual
title: Gateway Device Manual
doc_type: manual
version: "1.0"
simulation: "All content is fictional simulation data for a portfolio project."
---

# Gateway Device Manual

## Overview

The gateway is the hub that connects sensor nodes to the cloud platform. It forwards telemetry, receives configuration, and reports its own health every five minutes. This manual is fictional simulation content.

## LED Codes

A solid green LED means the gateway is online and connected. A blinking green LED means the gateway is connecting. A solid amber LED means the gateway is online on a local link but cannot reach the cloud. A blinking red LED means a hardware fault. No LED means the device has no power.

## Power and Reset

The gateway runs on 12 volt DC power. To restart the gateway, hold the reset button for three seconds and release it. To factory reset the gateway, hold the reset button for fifteen seconds until the LED turns white, then release it. A factory reset clears local configuration and the device must be provisioned again.

## Connectivity

The gateway prefers wired Ethernet and falls back to Wi-Fi. If both links fail, the gateway stores telemetry locally for up to twenty four hours and forwards it when a link returns.
