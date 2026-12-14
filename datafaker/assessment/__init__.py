"""Pre-release assessment of a finished synthetic database.

The evaluators in :mod:`datafaker.evaluators` help choose a generator for
each column while a configuration is being built. This package instead
judges the whole synthetic database against a threshold file, before it is
released, and writes a report that is safe to take out of the secure
environment: it contains aggregate figures only, never rows.

Checks are grouped into six assessment domains (see
:class:`datafaker.assessment.domains.Domain`); each domain is a release gate
with a pass, review or fail result.
"""
