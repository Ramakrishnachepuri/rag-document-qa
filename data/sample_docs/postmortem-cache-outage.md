# Postmortem: Checkout Cache Outage

> Sample document for the rag-document-qa demo. This incident, the company and the service names are fictional.

## Summary

On a Thursday afternoon the checkout service of the fictional retailer Kestrel Goods returned errors to about 18 percent of customers for 47 minutes. The root cause was an expired TLS certificate on the internal session cache cluster, which caused every checkout pod to fail its connection to the cache and fall back to a slow database path that quickly exhausted its connection pool.

## Timeline

The certificate expired at 14:02. The first customer-facing errors appeared at 14:03 and the CheckoutErrorRate alert paged the on-call engineer at 14:09. Engineers initially suspected a bad deployment and rolled back the 13:40 release, which did not help. The expired certificate was identified at 14:31 by reading the cache client logs, a renewed certificate was deployed at 14:44, and error rates returned to normal by 14:49.

## Root Cause

The session cache certificate had been issued manually two years earlier and was not tracked by the automated renewal system that manages every other internal certificate. No alert existed for certificates that were about to expire outside that system.

## What Went Well

The rollback procedure worked as documented and took under four minutes. The incident commander kept a written timeline in the incident channel, which made this postmortem straightforward to write.

## Action Items

Move the session cache certificate into the automated renewal system. Add an alert that fires 21 days before any internal certificate expires, regardless of how it was issued. Reduce the database fallback connection pool timeout from 30 seconds to 5 seconds so that the fallback fails fast instead of piling up requests. Add a runbook step to check certificate validity early when a whole dependency becomes unreachable at once.
