import os
import pandas as pd


def run_eda(input_csv: str, output_txt: str) -> None:
    os.makedirs(os.path.dirname(output_txt), exist_ok=True)

    df = pd.read_csv(input_csv)
    df["order_date"] = pd.to_datetime(df["order_date"], errors="coerce")
    df["units_sold"] = pd.to_numeric(df["units_sold"], errors="coerce")
    df["unit_price"] = pd.to_numeric(df["unit_price"], errors="coerce")

    df = df.dropna(subset=["order_date", "units_sold", "unit_price"]).copy()
    df["revenue"] = df["units_sold"] * df["unit_price"]
    df["year_month"] = df["order_date"].dt.to_period("M").astype(str)

    total_revenue = df["revenue"].sum()
    avg_order_value = df["revenue"].mean()
    total_units = df["units_sold"].sum()

    by_region = (
        df.groupby("region", as_index=False)
        .agg(orders=("order_id", "count"), units=("units_sold", "sum"), revenue=("revenue", "sum"))
        .sort_values("revenue", ascending=False)
    )

    by_category = (
        df.groupby("category", as_index=False)
        .agg(orders=("order_id", "count"), units=("units_sold", "sum"), revenue=("revenue", "sum"))
        .sort_values("revenue", ascending=False)
    )

    by_month = (
        df.groupby("year_month", as_index=False)
        .agg(orders=("order_id", "count"), revenue=("revenue", "sum"))
        .sort_values("year_month")
    )

    # Flag orders exceeding mean + 1.5 * std dev as high-value outliers
    threshold = df["revenue"].mean() + 1.5 * df["revenue"].std()
    outliers = df[df["revenue"] > threshold][["order_id", "order_date", "region", "product_name", "revenue"]]

    lines = [
        "SALES EXPLORATORY DATA ANALYSIS SUMMARY",
        "=" * 42,
        f"Total Records Analyzed : {len(df)}",
        f"Total Units Sold       : {int(total_units)}",
        f"Total Gross Revenue    : {total_revenue:,.2f}",
        f"Average Order Revenue  : {avg_order_value:,.2f}",
        "",
        "Revenue by Region:",
        by_region.to_string(index=False),
        "",
        "Revenue by Category:",
        by_category.to_string(index=False),
        "",
        "Monthly Revenue Trend:",
        by_month.to_string(index=False),
        "",
        f"High-Value Outliers (Revenue > {threshold:,.2f}):",
        outliers.to_string(index=False) if not outliers.empty else "None detected",
    ]

    report_text = "\n".join(lines)
    with open(output_txt, "w", encoding="utf-8") as f:
        f.write(report_text)

    print(report_text)


if __name__ == "__main__":
    run_eda("data/sales_records.csv", "output/eda_summary.txt")
