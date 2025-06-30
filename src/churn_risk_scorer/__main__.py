"""Main entry point for running churn_risk_scorer as a module."""

import utils.transport
import utils.session
from .cli import main

if __name__ == "__main__":
    main()
