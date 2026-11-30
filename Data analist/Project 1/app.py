"""
TrackPulse Analytics: Railway Gauge Modernization & Electrification Study
Creates dataset automatically, displays 4 interactive graphs on screen, and saves PNGs.
"""

from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# Unique multi-region synthetic dataset (2010–2024)
DATASET_CSV = """Fiscal_Year,Region,Broad_Gauge_km,Standard_Gauge_km,Narrow_Gauge_km,Electrified_km,Freight_Load_MT
2010,North,14200,450,1850,6200,210.5
2010,South,11800,320,1420,5100,185.0
2011,North,14550,610,1620,6850,224.2
2011,South,12050,490,1280,5540,192.8
2012,North,14900,820,1410,7400,238.0
2012,South,12350,680,1110,6020,205.4
2013,North,15320,1050,1190,8100,251.1
2013,South,12700,910,950,6650,218.0
2014,North,15780,1340,980,8950,266.7
2014,South,13100,1180,790,7300,231.5
2015,North,16200,1690,760,9800,280.4
2015,South,13520,1490,620,8120,246.9
2016,North,16650,2080,590,10950,295.0
2016,South,13950,1840,480,9050,261.2
2017,North,17100,2510,430,12200,312.8
2017,South,14400,2230,350,10100,278.4
2018,North,17580,2980,310,13600,330.1
2018,South,14850,2670,240,11350,294.0
2019,North,18020,3490,220,15100,348.6
2019,South,15300,3150,160,12700,311.5
2020,North,18300,3820,180,16150,339.2
2020,South,15600,3490,120,13650,302.0
2021,North,18790,4350,140,17600,368.4
2021,South,16050,3980,90,14900,329.8
2022,North,19250,4920,110,19200,392.1
2022,South,16500,4510,65,16300,352.6
2023,North,19720,5540,85,20950,418.5
2023,South,16980,5090,45,17850,376.3
2024,North,20180,6210,60,22800,445.0
2024,South,17450,5720,30,19500,401.2
"""


class RailAnalyticsPipeline:
    GAUGES = ["Broad_Gauge_km", "Standard_Gauge_km", "Narrow_Gauge_km"]

    def __init__(self, base_folder: Path):
        self.csv_file = base_folder / "regional_rail_network.csv"
        self.charts_dir = base_folder / "saved_charts"
        self.charts_dir.mkdir(parents=True, exist_ok=True)
        self.df = None
        self.national_df = None
        plt.style.use("ggplot")

    def prepare_data(self) -> None:
        # Write CSV automatically if not already present
        if not self.csv_file.exists():
            self.csv_file.write_text(DATASET_CSV.strip() + "\n", encoding="utf-8")
            print(f"[1/5] Dataset created at: {self.csv_file}")

        raw = pd.read_csv(self.csv_file).dropna(how="all")
        num_cols = self.GAUGES + ["Electrified_km", "Freight_Load_MT"]
        raw[num_cols] = raw[num_cols].apply(pd.to_numeric, errors="coerce").fillna(0.0)
        raw["Fiscal_Year"] = raw["Fiscal_Year"].astype(int)
        self.df = raw

        # Aggregate North + South into national annual figures
        nat = (
            raw.groupby("Fiscal_Year", as_index=False)[num_cols]
            .sum()
            .sort_values("Fiscal_Year")
            .reset_index(drop=True)
        )
        nat["Total_Track_km"] = nat[self.GAUGES].sum(axis=1)

        for col in self.GAUGES:
            nat[col.replace("_km", "_Share")] = (nat[col] / nat["Total_Track_km"]) * 100

        nat["Electrified_Pct"] = (nat["Electrified_km"] / nat["Total_Track_km"]) * 100
        self.national_df = nat
        print(f"[2/5] Processed {len(raw)} regional rows across {len(nat)} fiscal years.")

    def chart_1_regional_trends(self) -> None:
        """Graph 1: Side-by-side line charts for North vs South regions."""
        fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=True)
        palette = ["#1f77b4", "#2ca02c", "#d62728"]
        names = ["Broad Gauge", "Standard Gauge", "Narrow Gauge"]

        for idx, region in enumerate(["North", "South"]):
            sub = self.df[self.df["Region"] == region].sort_values("Fiscal_Year")
            for col, color, label in zip(self.GAUGES, palette, names):
                axes[idx].plot(sub["Fiscal_Year"], sub[col], marker="o", color=color, label=label, linewidth=2)
            axes[idx].set_title(f"{region} Zone Track Evolution", fontweight="bold")
            axes[idx].set_xlabel("Fiscal Year")

        axes[0].set_ylabel("Track Length (km)")
        axes[1].legend(loc="center left", bbox_to_anchor=(1.02, 0.5))
        fig.suptitle("Chart 1: Regional Gauge Transition (2010–2024)", fontsize=13, fontweight="bold")
        plt.tight_layout()
        plt.savefig(self.charts_dir / "chart1_regional_trends.png", dpi=150, bbox_inches="tight")
        plt.show()

    def chart_2_share_composition(self) -> None:
        """Graph 2: Stacked area chart showing percentage share shift."""
        fig, ax = plt.subplots(figsize=(10, 5))
        years = self.national_df["Fiscal_Year"]
        shares = [
            self.national_df["Broad_Gauge_Share"],
            self.national_df["Standard_Gauge_Share"],
            self.national_df["Narrow_Gauge_Share"],
        ]
        ax.stackplot(
            years,
            shares,
            labels=["Broad Gauge (%)", "Standard Gauge (%)", "Narrow Gauge (%)"],
            colors=["#2b5c8f", "#2ca02c", "#d62728"],
            alpha=0.85,
        )
        ax.set_title("Chart 2: National Track Share Composition (%)", fontsize=13, fontweight="bold")
        ax.set_xlabel("Fiscal Year")
        ax.set_ylabel("Share of Total Network (%)")
        ax.set_ylim(0, 100)
        ax.legend(loc="lower left", facecolor="white")
        plt.tight_layout()
        plt.savefig(self.charts_dir / "chart2_share_composition.png", dpi=150)
        plt.show()

    def chart_3_freight_correlation(self) -> None:
        """Graph 3: Scatter plot + linear trendline of Standard Gauge vs Freight Load."""
        fig, ax = plt.subplots(figsize=(9, 5))
        x = self.national_df["Standard_Gauge_km"].to_numpy()
        y = self.national_df["Freight_Load_MT"].to_numpy()

        ax.scatter(x, y, s=75, color="#1f77b4", zorder=3, label="Observed Yearly Data")
        m, b = np.polyfit(x, y, 1)
        ax.plot(x, m * x + b, color="#ff7f0e", linewidth=2.5, label="Linear Regression Fit")

        r_val = np.corrcoef(x, y)[0, 1]
        ax.set_title(f"Chart 3: Standard Gauge vs. Freight Capacity (r = {r_val:.3f})", fontweight="bold")
        ax.set_xlabel("Standard Gauge Track (km)")
        ax.set_ylabel("Freight Carried (Million Tonnes)")
        ax.legend()
        plt.tight_layout()
        plt.savefig(self.charts_dir / "chart3_freight_correlation.png", dpi=150)
        plt.show()

    def chart_4_electrification_vs_narrow(self) -> None:
        """Graph 4: Dual-axis chart of Electrification % vs Narrow Gauge retirement."""
        fig, ax1 = plt.subplots(figsize=(10, 5))
        years = self.national_df["Fiscal_Year"]

        ax1.plot(
            years,
            self.national_df["Electrified_Pct"],
            color="#008080",
            marker="s",
            linewidth=2.5,
            label="Electrified (%)",
        )
        ax1.set_xlabel("Fiscal Year")
        ax1.set_ylabel("Electrified Track (%)", color="#008080", fontweight="bold")
        ax1.tick_params(axis="y", labelcolor="#008080")

        ax2 = ax1.twinx()
        ax2.bar(
            years,
            self.national_df["Narrow_Gauge_km"],
            color="#b22222",
            alpha=0.3,
            width=0.6,
            label="Narrow Gauge (km)",
        )
        ax2.set_ylabel("Remaining Narrow Gauge (km)", color="#b22222", fontweight="bold")
        ax2.tick_params(axis="y", labelcolor="#b22222")
        ax2.grid(False)

        plt.title("Chart 4: Electrification Growth vs. Narrow Gauge Phase-Out", fontweight="bold")
        fig.tight_layout()
        plt.savefig(self.charts_dir / "chart4_electrification_vs_narrow.png", dpi=150)
        plt.show()

    def print_summary(self) -> None:
        years_span = self.national_df["Fiscal_Year"].iloc[-1] - self.national_df["Fiscal_Year"].iloc[0]
        print("\n" + "=" * 62)
        print("RAILWAY GAUGE ANALYTICS SUMMARY (2010–2024)")
        print("=" * 62)
        for col in self.GAUGES:
            start_v = self.national_df[col].iloc[0]
            end_v = self.national_df[col].iloc[-1]
            cagr = ((end_v / start_v) ** (1 / years_span) - 1) * 100
            print(f"• {col:<20}: {start_v:>7,.0f} km -> {end_v:>7,.0f} km  (CAGR: {cagr:+.2f}%)")
        print("-" * 62)
        print(f"• All 4 charts saved in: {self.charts_dir.resolve()}")
        print("=" * 62)

    def run(self) -> None:
        self.prepare_data()
        print("[3/5] Displaying Chart 1 & Chart 2 (close each chart window to see the next)...")
        self.chart_1_regional_trends()
        self.chart_2_share_composition()
        print("[4/5] Displaying Chart 3 & Chart 4...")
        self.chart_3_freight_correlation()
        self.chart_4_electrification_vs_narrow()
        print("[5/5] Generating summary report...")
        self.print_summary()


if __name__ == "__main__":
    project_folder = Path(__file__).resolve().parent
    app = RailAnalyticsPipeline(base_folder=project_folder)
    app.run()
