"""Privacy and anonymity evaluators."""

import abc

import pandas


class PrivacyMeasure(abc.ABC):
    """A measure of privacy derrived from the synthetic distribution or sample."""

    @abc.abstractmethod
    def calculate(self, dataset: pandas.DataFrame) -> int:
        """Compute the privacy measure for `dataset`."""


class KAnonymity(PrivacyMeasure):
    """
    K-anonymity measure of privacy.

    The size of the smallest group of records that share the same values for the quasi-identifiers.
    Quasi-identifiers are columns that, individually do not necessarily identify an individual, but
    may do so in combination (e.g. individually: postcode, age, ethnic group, and gender are not
    unique but together they may be).
    """

    def __init__(self, quasi_identifiers: list[str] | None = None):
        """Set up the KAnonymity evaluator."""
        self.quasi_identifiers = quasi_identifiers or []

    def calculate(self, dataset: pandas.DataFrame) -> int:
        """Compute the k-anonymity of a dataset.

        Args:
            dataset (pd.DataFrame): The dataset to evaluate.
            quasi_identifiers (list): List of column names that are considered quasi-identifiers.

        Returns:
            int: The k-anonymity value of the dataset.
        """
        group_sizes = dataset.groupby(self.quasi_identifiers).size()
        return group_sizes.min()
