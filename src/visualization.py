import matplotlib.pyplot as plt
import seaborn as sns

from config import (
    FIGURES_DIR,
    CLASS_ORDER,
    CLASS_COLORS,
    FIGURE_DPI,
    FEATURES,
    FEATURE_COLORS,
    FEATURE_LABELS,
    HISTOGRAM_BINS
)


# ==========================================
# 1. CONFIGURE VISUALIZATION STYLE
# ==========================================

def configure_plot_style():

    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font_scale=1.1
    )

    plt.rcParams.update({
        "figure.facecolor": "white",
        "axes.facecolor": "white",
        "axes.titleweight": "bold",
        "axes.titlesize": 16,
        "axes.labelsize": 12,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "grid.alpha": 0.25
    })


# ==========================================
# 2. SAVE FIGURES
# ==========================================

def save_figure(fig, filename):

    FIGURES_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    file_path = FIGURES_DIR / filename

    fig.savefig(
        file_path,
        dpi=FIGURE_DPI,
        bbox_inches="tight",
        facecolor="white"
    )

    print(f"Figure saved: {file_path}")


# ==========================================
# 3. CLASS DISTRIBUTION
# ==========================================

def plot_class_distribution(y_train):

    configure_plot_style()

    # Calculate class frequencies

    counts = (
        y_train.value_counts()
        .reindex(CLASS_ORDER, fill_value=0)
    )

    percentages = counts / len(y_train) * 100

    colors = [
        CLASS_COLORS[label]
        for label in CLASS_ORDER
    ]

    # Create figure

    fig, ax = plt.subplots(figsize=(9, 6))

    bars = ax.bar(
        counts.index,
        counts.values,
        color=colors,
        width=0.55,
        edgecolor="white"
    )

    # Add frequency and percentage labels

    for bar, count, percentage in zip(
        bars, counts, percentages
    ):

        ax.annotate(
            f"{count:,}\n({percentage:.2f}%)",

            xy=(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height()
            ),

            xytext=(0, 6),

            textcoords="offset points",

            ha="center",

            va="bottom",

            fontsize=11,

            fontweight="bold"
        )

    # Figure customization

    ax.set_title(
        "Class Distribution in the Training Dataset",
        pad=20
    )

    ax.set_xlabel("Astronomical Object Class")

    ax.set_ylabel("Number of Observations")

    ax.set_ylim(0, counts.max() * 1.20)

    ax.grid(axis="x", visible=False)

    ax.yaxis.set_major_formatter("{x:,.0f}")

    fig.tight_layout()

    # Save and display

    save_figure(
        fig,
        "01_class_distribution.png"
    )

    plt.show()

    plt.close(fig)

    # Console report

    print("\n========== CLASS DISTRIBUTION ==========")

    for label in CLASS_ORDER:

        print(
            f"{label}: {counts[label]:,} "
            f"({percentages[label]:.2f}%)"
        )

# ==========================================
# 4. FEATURE DISTRIBUTIONS
# ==========================================

def plot_feature_distributions(X_train):

    configure_plot_style()

    # Create six subplots

    fig, axes = plt.subplots(
        nrows=2,
        ncols=3,
        figsize=(16, 9)
    )

    axes = axes.flatten()

    print("\n========== FEATURE DISTRIBUTIONS ==========")

    for ax, feature in zip(axes, FEATURES):

        # Extract feature values

        values = X_train[feature]

        # Calculate descriptive statistics

        mean_value = values.mean()

        median_value = values.median()

        skewness = values.skew()

        # Plot histogram

        sns.histplot(
            x=values,
            bins=HISTOGRAM_BINS,
            color=FEATURE_COLORS[feature],
            edgecolor="white",
            linewidth=0.4,
            alpha=0.85,
            ax=ax
        )

        # Mean line

        ax.axvline(
            mean_value,
            color="#DC2626",
            linestyle="--",
            linewidth=2,
            label=f"Mean = {mean_value:.2f}"
        )

        # Median line

        ax.axvline(
            median_value,
            color="#111827",
            linestyle=":",
            linewidth=2,
            label=f"Median = {median_value:.2f}"
        )

        # Customize subplot

        ax.set_title(
            FEATURE_LABELS[feature],
            fontsize=13,
            pad=12
        )

        ax.set_xlabel(
            "Redshift" if feature == "redshift"
            else "Magnitude"
        )

        ax.set_ylabel("Frequency")

        ax.legend(
            fontsize=9,
            frameon=True
        )

        ax.grid(axis="x", visible=False)

        ax.yaxis.set_major_formatter("{x:,.0f}")

        # Print statistics

        print(f"\nFeature: {feature}")

        print(f"Mean: {mean_value:.4f}")

        print(f"Median: {median_value:.4f}")

        print(f"Standard deviation: {values.std():.4f}")

        print(f"Skewness: {skewness:.4f}")

    # Main figure title

    fig.suptitle(
        "Distribution of Input Features in the Training Dataset",
        fontsize=18,
        fontweight="bold"
    )

    fig.tight_layout(rect=[0, 0, 1, 0.95])

    # Save and display

    save_figure(
        fig,
        "02_feature_distributions.png"
    )

    plt.show()

    plt.close(fig)