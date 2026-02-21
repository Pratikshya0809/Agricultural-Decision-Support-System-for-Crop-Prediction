# utils package
from .preprocessing  import load_dataset, preprocess, split_and_scale, get_dataset_summary
from .model_trainer  import tune_random_forest, train_random_forest, evaluate_model, train_comparison_models
from .predictor      import predict_crop, recommend_fertilizer
from .visualizations import (
    plot_feature_importance, plot_confusion_matrix,
    plot_class_distribution, plot_correlation_heatmap,
    plot_model_comparison, plot_cv_scores, plot_feature_boxplot,
)
