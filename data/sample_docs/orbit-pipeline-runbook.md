# Orbit Ingestion Pipeline Runbook

> Sample document for the rag-document-qa demo. "Orbit" is a fictional data platform; all names, numbers and procedures here are invented for illustration.

## Overview

The Orbit ingestion pipeline moves clickstream events from the edge collectors into the analytics warehouse. Events land in the raw zone as compressed JSON files every five minutes, are validated and deduplicated by the Refinery job, and are published to curated tables that downstream dashboards read. The pipeline is owned by the Data Platform team, and the primary on-call rotation changes every Tuesday at 10:00 local time.

## Service Level Objectives

Curated tables must be no more than 45 minutes behind real time for 99 percent of each calendar month. The deduplication rate is expected to stay below 2 percent; a sustained rate above 5 percent usually indicates that an edge collector is retrying uploads after timeouts. Data completeness is checked hourly by comparing event counts in the raw and curated zones, and a gap larger than 0.5 percent pages the on-call engineer.

## Backfills

Backfills are run with the `orbit-backfill` command and must always target a closed date range. Never backfill the current day, because the live Refinery job is still writing to those partitions and the two writers will produce duplicate rows. Large backfills of more than seven days should be split into daily runs and scheduled outside the 08:00 to 18:00 business window so that they do not compete with interactive warehouse queries.

## Common Failures

The most frequent alert is RefineryLagHigh, which fires when the curated tables fall more than 30 minutes behind. The first step is to check whether the Refinery job is stuck on a single oversized file; files larger than 2 GB are quarantined automatically, but older files may need to be moved to the quarantine prefix by hand. Schema drift is the second most common failure: when a producer adds a field without registering it, validation rejects the batch, and the fix is to register the new field in the schema registry and replay the rejected batch.

## Escalation

If lag exceeds two hours or data loss is suspected, the on-call engineer escalates to the Data Platform lead and opens an incident in the incident channel. Customer-facing teams are notified once the curated tables are more than three hours behind.
