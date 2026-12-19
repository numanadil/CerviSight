"""
==========================================================
Evaluation Module

Base class for all evaluation components.

==========================================================
"""

from src.utils.base_module import BaseModule


class EvaluationModule(BaseModule):
    """
    Parent class for all evaluation modules.

    Provides access to:
        • experiment directory
        • plots
        • reports
        • metrics
        • predictions
        • logging
    """

    def __init__(self, config):

        super().__init__(config)

        self.tasks = config.TASKS
        self.class_names = config.CLASS_NAMES
        self.figure_dpi = config.FIGURE_DPI
        self.figure_size = config.FIGURE_SIZE
        self.plot_format = config.PLOT_FORMAT
        self.save_figures = config.SAVE_FIGURES
        self.show_figures = config.SHOW_FIGURES