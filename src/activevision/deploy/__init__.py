"""Deployment of a confirmed inspection policy.

A design reaches deployment in three steps, each refusing to run unless the one before it holds:

1. research: a pre-registered, sealed design passes the frozen gate on its hold-out (``activevision.experiments``);
2. :mod:`activevision.deploy.bundle`: the sealed artifacts are exported to a self-contained, hash-manifested bundle,
   only if the confirmation authorised deployment;
3. :mod:`activevision.deploy.inspector`: the bundle is verified and run on one capture at a time, paying only for the
   steps the policy takes.

The command line (:mod:`activevision.deploy.cli`) and the desktop application (:mod:`activevision.deploy.gui`) are thin
shells over the inspector.
"""
