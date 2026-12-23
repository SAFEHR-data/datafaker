"""Pre-release assessment of a finished synthetic database.

The evaluators in :mod:`datafaker.evaluators` help choose a generator for
each column while a configuration is being built. This package instead
judges the whole synthetic database against a threshold file before it is
released, and reports aggregate figures rather than rows.

Checks are grouped into assessment domains (see
:class:`datafaker.assessment.domains.Domain`); each domain is a release gate
with a pass, review or fail result.
"""
