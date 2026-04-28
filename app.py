import streamlit as st
import pandas as pd
import json
import os
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

# ══════════════════════════════════════════════════════════════
# CẤU HÌNH TRANG
# ══════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="Flight Delay Dashboard",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────
st.markdown("""
<style>
    .block-container { padding-top: 1.5rem; }
    .metric-container { background: #f8f9fb; border-radius: 10px; padding: 16px; border: 1px solid #eef0f3; }
    div[data-testid="metric-container"] { background: #f8f9fb; border: 1px solid #eef0f3; border-radius: 10px; padding: 12px 16px; }
    .section-label { font-size: 11px; color: #aaa; text-transform: uppercase; letter-spacing: .06em; margin-bottom: 8px; }
    .badge-red    { background: #fee2e2; color: #991b1b; padding: 2px 10px; border-radius: 6px; font-size: 12px; font-weight: 500; }
    .badge-amber  { background: #fef3c7; color: #92400e; padding: 2px 10px; border-radius: 6px; font-size: 12px; font-weight: 500; }
    .badge-green  { background: #d1fae5; color: #065f46; padding: 2px 10px; border-radius: 6px; font-size: 12px; font-weight: 500; }
    h1 { letter-spacing: -.02em; }
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════
# LOAD DATA
# ══════════════════════════════════════════════════════════════
DATA_DIR = "data"   # ← thư mục chứa file CSV/JSON sau khi giải nén

@st.cache_data
def load_data():
    missing = []
    files_needed = [
        "overview.json", "monthly.csv", "seasonal.csv",
        "airports.csv",  "carriers.csv", "causes.json",
        "ml_predictions.csv",
    ]
    for f in files_needed:
        if not os.path.exists(os.path.join(DATA_DIR, f)):
            missing.append(f)
    if missing:
        return None, missing

    overview  = json.load(open(f"{DATA_DIR}/overview.json"))
    monthly   = pd.read_csv(f"{DATA_DIR}/monthly.csv")
    seasonal  = pd.read_csv(f"{DATA_DIR}/seasonal.csv")
    airports  = pd.read_csv(f"{DATA_DIR}/airports.csv")
    carriers  = pd.read_csv(f"{DATA_DIR}/carriers.csv")
    causes    = json.load(open(f"{DATA_DIR}/causes.json"))
    ml        = pd.read_csv(f"{DATA_DIR}/ml_predictions.csv")

    return {
        "overview": overview,
        "monthly":  monthly,
        "seasonal": seasonal,
        "airports": airports,
        "carriers": carriers,
        "causes":   causes,
        "ml":       ml,
    }, []

data, missing = load_data()

# ── Hướng dẫn nếu thiếu file ─────────────────────────────────
if missing:
    st.error("⚠️ Thiếu file data. Hãy chạy **export_cell.py** trên Colab trước!")
    st.markdown("**File còn thiếu:**")
    for f in missing:
        st.markdown(f"- `data/{f}`")
    st.markdown("""
**Cách fix:**
1. Chạy cell `export_cell.py` ở cuối notebook Colab
2. Tải `spark_app_data.zip` về
3. Giải nén vào thư mục `data/` cạnh file `app.py` này
4. Chạy lại: `streamlit run app.py`
""")
    st.stop()

ov = data["overview"]
monthly   = data["monthly"]
seasonal  = data["seasonal"]
airports  = data["airports"].sort_values("delay_rate_pct", ascending=False)
carriers  = data["carriers"].sort_values("delay_rate_pct", ascending=False)
causes    = data["causes"]
ml        = data["ml"].sort_values("avg_prob_high_delay_pct", ascending=False)

MONTH_LABELS = ["T1","T2","T3","T4","T5","T6","T7","T8","T9","T10","T11","T12"]

# ══════════════════════════════════════════════════════════════
# SIDEBAR
# ══════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("## ✈️ Flight Delay")
    st.markdown("**Apache Spark · BTS 2003–2023**")
    st.divider()

    page = st.radio("Chọn trang", [
        "Giới thiệu",
        "Tổng quan",
        "Phân tích theo thời gian",
        "Sân bay & Hãng bay",
        "Dự báo ML (GBT)",
        "Khuyến nghị chính sách",
    ])

    st.divider()
    st.markdown(f"**Dữ liệu:**")
    st.markdown(f"- {ov['total_flights']/1e6:.1f}M chuyến bay")
    st.markdown(f"- {int(ov['n_carriers'])} hãng · {int(ov['n_airports'])} sân bay")
    st.markdown(f"- Năm 2003–2023")
# ══════════════════════════════════════════════════════════════
# TRANG: GIỚI THIỆU
# ══════════════════════════════════════════════════════════════
if page == "Giới thiệu":
    st.title("Giới thiệu dự án")

    st.subheader("📊 Dataset")
    st.markdown("""
Dataset được lấy từ US Bureau of Transportation Statistics (BTS),
bao gồm dữ liệu chuyến bay nội địa Mỹ giai đoạn 2003–2023.

Dữ liệu chứa các thông tin:
- Hãng bay (carrier)
- Sân bay đi / đến (origin, destination)
- Thời gian (tháng, mùa)
- Thông tin delay và nguyên nhân delay

Dataset có quy mô lớn (hàng triệu bản ghi), phù hợp xử lý bằng Apache Spark.
    """)

    st.subheader("🎯 Mục tiêu bài toán")
    st.markdown("""
Mục tiêu của dự án là phân tích và dự đoán tình trạng delay trong hệ thống hàng không Mỹ.

Cụ thể:
- Xác định sân bay và hãng bay có tỷ lệ delay cao
- Phân tích xu hướng delay theo thời gian
- Xây dựng mô hình học máy để dự đoán nguy cơ delay ở cấp độ hệ thống (airport-level risk)

Kết quả giúp hỗ trợ cơ quan quản lý đưa ra quyết định giảm thiểu delay.

    """)
# ══════════════════════════════════════════════════════════════
# TRANG 1: TỔNG QUAN
# ══════════════════════════════════════════════════════════════
if page == "Tổng quan":
    st.title("Tổng quan hệ thống hàng không Mỹ")
    st.caption("Kết quả phân tích từ Apache Spark · US Bureau of Transportation Statistics")

    # KPI
    c1, c2, c3, c4, c5 = st.columns(5)
    c1.metric("Tổng chuyến bay",   f"{ov['total_flights']/1e6:.1f}M")
    c2.metric("Tỉ lệ trễ TB",      f"{ov['delay_rate_pct']:.1f}%")
    c3.metric("Tổng phút delay",   f"{ov['total_delay_M_min']:.0f}M phút")
    c4.metric("Chi phí ước tính",  f"${ov['cost_billion_usd']:.0f}B")
    c5.metric("Hãng / Sân bay",    f"{int(ov['n_carriers'])} / {int(ov['n_airports'])}")

    st.divider()

    col1, col2 = st.columns(2)

    # Delay theo tháng
    with col1:
        st.subheader("Delay rate theo tháng")
        monthly_plot = monthly.copy()
        monthly_plot["tháng"] = MONTH_LABELS
        fig = px.line(
            monthly_plot, x="tháng", y="delay_rate_pct",
            markers=True, color_discrete_sequence=["#378ADD"],
        )
        fig.add_hline(y=monthly_plot["delay_rate_pct"].mean(),
                      line_dash="dash", line_color="#E24B4A",
                      annotation_text=f"TB: {monthly_plot['delay_rate_pct'].mean():.1f}%")
        fig.update_layout(
            yaxis_title="Delay rate (%)", xaxis_title="",
            height=300, margin=dict(t=10,b=20,l=20,r=10),
            plot_bgcolor="white", paper_bgcolor="white",
        )
        fig.update_yaxes(gridcolor="#f0f2f7")
        st.plotly_chart(fig, width="stretch")

    # Nguyên nhân delay
    with col2:
        st.subheader("Cơ cấu nguyên nhân delay")
        cause_df = pd.DataFrame([
            {"Nguyên nhân": "Hãng bay",       "Triệu phút": causes["carrier_M"]},
            {"Nguyên nhân": "Máy bay đến muộn","Triệu phút": causes["late_aircraft_M"]},
            {"Nguyên nhân": "NAS",             "Triệu phút": causes["nas_M"]},
            {"Nguyên nhân": "Thời tiết",       "Triệu phút": causes["weather_M"]},
            {"Nguyên nhân": "An ninh",         "Triệu phút": causes["security_M"]},
        ])
        fig2 = px.pie(
            cause_df, values="Triệu phút", names="Nguyên nhân",
            color_discrete_sequence=["#E24B4A","#EF9F27","#378ADD","#1D9E75","#888780"],
            hole=0.5,
        )
        fig2.update_layout(
            height=300, margin=dict(t=10,b=10,l=10,r=10),
            showlegend=True, legend=dict(orientation="v", x=1.0),
        )
        st.plotly_chart(fig2, width="stretch")

    # Delay theo mùa
    st.subheader("Delay rate theo mùa")
    season_order = seasonal.sort_values("delay_rate_pct", ascending=False)
    fig3 = px.bar(
        season_order, x="season", y="delay_rate_pct",
        color="delay_rate_pct",
        color_continuous_scale=["#1D9E75","#EF9F27","#E24B4A"],
        text="delay_rate_pct",
    )
    fig3.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
    fig3.update_layout(
        height=280, yaxis_title="Delay rate (%)", xaxis_title="",
        coloraxis_showscale=False, margin=dict(t=20,b=10),
        plot_bgcolor="white", paper_bgcolor="white",
    )
    fig3.update_yaxes(gridcolor="#f0f2f7")
    st.plotly_chart(fig3, width="stretch")


# ══════════════════════════════════════════════════════════════
# TRANG 2: PHÂN TÍCH THEO THỜI GIAN
# ══════════════════════════════════════════════════════════════
elif page == "Phân tích theo thời gian":
    st.title("Phân tích theo thời gian")

    monthly_plot = monthly.copy()
    monthly_plot["tháng"] = MONTH_LABELS

    col1, col2 = st.columns(2)
    worst = monthly_plot.loc[monthly_plot["delay_rate_pct"].idxmax()]
    best  = monthly_plot.loc[monthly_plot["delay_rate_pct"].idxmin()]
    col1.metric("Tháng tệ nhất",  f"Tháng {int(worst['month'])}",  f"{worst['delay_rate_pct']:.1f}%")
    col2.metric("Tháng tốt nhất", f"Tháng {int(best['month'])}",   f"{best['delay_rate_pct']:.1f}%")

    st.subheader("Delay rate & Tổng chuyến bay theo tháng")
    fig = make_subplots(specs=[[{"secondary_y": True}]])
    fig.add_trace(go.Scatter(
        x=monthly_plot["tháng"], y=monthly_plot["delay_rate_pct"],
        name="Delay rate (%)", line=dict(color="#378ADD", width=2.5),
        mode="lines+markers", marker=dict(size=7),
    ), secondary_y=False)
    fig.add_trace(go.Bar(
        x=monthly_plot["tháng"], y=monthly_plot["total_flights"],
        name="Tổng chuyến bay", marker_color="rgba(55,138,221,0.12)",
        yaxis="y2",
    ), secondary_y=True)
    fig.update_layout(
        height=380, margin=dict(t=20,b=20,l=20,r=20),
        plot_bgcolor="white", paper_bgcolor="white",
        legend=dict(orientation="h", yanchor="bottom", y=1.02),
    )
    fig.update_yaxes(title_text="Delay rate (%)", gridcolor="#f0f2f7", secondary_y=False)
    fig.update_yaxes(title_text="Tổng chuyến bay", secondary_y=True, showgrid=False)
    st.plotly_chart(fig, width="stretch")

    st.subheader("Phân tích theo mùa")
    col1, col2 = st.columns(2)
    with col1:
        fig2 = px.bar(
            seasonal.sort_values("delay_rate_pct", ascending=True),
            x="delay_rate_pct", y="season", orientation="h",
            color="delay_rate_pct",
            color_continuous_scale=["#1D9E75","#EF9F27","#E24B4A"],
            text="delay_rate_pct",
        )
        fig2.update_traces(texttemplate="%{text:.1f}%", textposition="outside")
        fig2.update_layout(
            height=260, margin=dict(t=10,b=10,l=10,r=60),
            coloraxis_showscale=False, xaxis_title="Delay rate (%)", yaxis_title="",
            plot_bgcolor="white", paper_bgcolor="white",
        )
        st.plotly_chart(fig2, width="stretch")
    with col2:
        worst_s = seasonal.iloc[seasonal["delay_rate_pct"].idxmax()]
        st.markdown("**Insight:**")
        st.info(f"""
**Mùa rủi ro cao nhất:** {worst_s['season']} — {worst_s['delay_rate_pct']:.1f}%

**Khuyến nghị:**
- Tăng slot ATC vào tháng {int(worst['month'])}–{int(worst['month'])+1}
- Ưu tiên bảo trì hạ tầng vào tháng {int(best['month'])} (thấp điểm)
- Cảnh báo hành khách trước mùa cao điểm 30 ngày
        """)


# ══════════════════════════════════════════════════════════════
# TRANG 3: SÂN BAY & HÃNG BAY
# ══════════════════════════════════════════════════════════════
elif page == "Sân bay & Hãng bay":
    st.title("Phân tích sân bay & hãng bay")

    tab1, tab2 = st.tabs(["🛬 Sân bay", "✈️ Hãng bay"])

    with tab1:
        n_ap = st.slider("Số sân bay hiển thị", 5, min(20, len(airports)), 15)
        top_ap = airports.head(n_ap).sort_values("delay_rate_pct")

        # Gán màu theo mức rủi ro
        top_ap["color"] = top_ap["delay_rate_pct"].apply(
            lambda x: "#E24B4A" if x >= 25 else "#EF9F27" if x >= 18 else "#1D9E75"
        )

        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Delay rate (%)")
            fig = go.Figure(go.Bar(
                x=top_ap["delay_rate_pct"], y=top_ap["airport"],
                orientation="h", text=top_ap["delay_rate_pct"].apply(lambda x: f"{x:.1f}%"),
                textposition="outside", marker_color=top_ap["color"],
            ))
            fig.add_vline(x=20, line_dash="dash", line_color="#888",
                          annotation_text="Ngưỡng FAA 20%")
            fig.update_layout(
                height=max(300, n_ap * 30), margin=dict(t=10,b=10,l=10,r=60),
                xaxis_title="Delay rate (%)", yaxis_title="",
                plot_bgcolor="white", paper_bgcolor="white",
            )
            st.plotly_chart(fig, width="stretch")

        with col2:
            st.subheader("Chi phí ước tính (tỉ USD)")
            if "est_cost_billion_usd" in top_ap.columns:
                fig2 = go.Figure(go.Bar(
                    x=top_ap["est_cost_billion_usd"], y=top_ap["airport"],
                    orientation="h",
                    text=top_ap["est_cost_billion_usd"].apply(lambda x: f"${x:.3f}B"),
                    textposition="outside", marker_color="#EF9F27",
                ))
                fig2.update_layout(
                    height=max(300, n_ap * 30), margin=dict(t=10,b=10,l=10,r=80),
                    xaxis_title="Tỉ USD", yaxis_title="",
                    plot_bgcolor="white", paper_bgcolor="white",
                )
                st.plotly_chart(fig2, width="stretch")
            else:
                st.info("Không có cột est_cost_billion_usd trong airports.csv")

        # Bảng chi tiết
        st.subheader("Bảng chi tiết")
        display_ap = airports.head(n_ap).copy()
        display_ap["Mức độ"] = display_ap["delay_rate_pct"].apply(
            lambda x: "🔴 Rủi ro cao" if x >= 25 else "🟡 Theo dõi" if x >= 18 else "🟢 Ổn định"
        )
        st.dataframe(display_ap[["airport","airport_name","total_flights","delay_rate_pct","avg_delay_min","Mức độ"]].rename(columns={
            "airport": "Code", "airport_name": "Tên sân bay",
            "total_flights": "Chuyến bay", "delay_rate_pct": "Delay %",
            "avg_delay_min": "TB phút delay",
        }), width="stretch", hide_index=True)

    with tab2:
        n_ca = st.slider("Số hãng hiển thị", 5, min(20, len(carriers)), 10)
        top_ca = carriers.head(n_ca).sort_values("delay_rate_pct")
        top_ca["color"] = top_ca["delay_rate_pct"].apply(
            lambda x: "#E24B4A" if x >= 25 else "#EF9F27" if x >= 18 else "#1D9E75"
        )

        col1, col2 = st.columns([2, 1])
        with col1:
            st.subheader("Delay rate theo hãng bay")
            fig = go.Figure(go.Bar(
                x=top_ca["delay_rate_pct"], y=top_ca["carrier"],
                orientation="h", text=top_ca["delay_rate_pct"].apply(lambda x: f"{x:.1f}%"),
                textposition="outside", marker_color=top_ca["color"],
            ))
            fig.add_vline(x=18, line_dash="dash", line_color="#EF9F27",
                          annotation_text="Theo dõi 18%")
            fig.add_vline(x=25, line_dash="dash", line_color="#E24B4A",
                          annotation_text="Rủi ro 25%")
            fig.update_layout(
                height=max(300, n_ca * 36), margin=dict(t=10,b=10,l=10,r=60),
                xaxis_title="Delay rate (%)", yaxis_title="",
                plot_bgcolor="white", paper_bgcolor="white",
            )
            st.plotly_chart(fig, width="stretch")

        with col2:
            st.subheader("Phân loại")
            high   = (carriers["delay_rate_pct"] >= 25).sum()
            medium = ((carriers["delay_rate_pct"] >= 18) & (carriers["delay_rate_pct"] < 25)).sum()
            low    = (carriers["delay_rate_pct"] < 18).sum()
            st.metric("🔴 Rủi ro cao",  f"{high} hãng",   ">25%")
            st.metric("🟡 Cần theo dõi", f"{medium} hãng", "18–25%")
            st.metric("🟢 Ổn định",     f"{low} hãng",    "<18%")


# ══════════════════════════════════════════════════════════════
# TRANG 4: DỰ BÁO ML
# ══════════════════════════════════════════════════════════════
elif page == "Dự báo ML (GBT)":
    st.title("Dự báo nguy cơ delay — GBT Classifier")
    st.caption("Model: Gradient Boosted Trees · Spark MLlib · AUC-ROC ≥ 0.85")

    col1, col2, col3 = st.columns(3)
    urgent  = (ml["avg_prob_high_delay_pct"] >= 60).sum()
    watch   = ((ml["avg_prob_high_delay_pct"] >= 40) & (ml["avg_prob_high_delay_pct"] < 60)).sum()
    monitor = ((ml["avg_prob_high_delay_pct"] >= 20) & (ml["avg_prob_high_delay_pct"] < 40)).sum()
    col1.metric("🔴 Can thiệp ngay",  f"{urgent} sân bay",  "prob ≥ 60%")
    col2.metric("🟡 Theo dõi tăng cường", f"{watch} sân bay", "prob 40–60%")
    col3.metric("🟢 Giám sát định kỳ",    f"{monitor} sân bay","prob 20–40%")

    st.subheader("Xác suất delay cao theo sân bay")
    n_ml = st.slider("Số sân bay", 10, min(30, len(ml)), 20)
    ml_top = ml.head(n_ml).sort_values("avg_prob_high_delay_pct")
    ml_top["color"] = ml_top["avg_prob_high_delay_pct"].apply(
        lambda x: "#E24B4A" if x >= 60 else "#EF9F27" if x >= 40 else "#1D9E75"
    )

    fig = go.Figure(go.Bar(
        x=ml_top["avg_prob_high_delay_pct"], y=ml_top["airport"],
        orientation="h",
        text=ml_top["avg_prob_high_delay_pct"].apply(lambda x: f"{x:.1f}%"),
        textposition="outside", marker_color=ml_top["color"],
    ))
    fig.add_vline(x=60, line_dash="dash", line_color="#E24B4A",
                  annotation_text="Ngưỡng can thiệp 60%")
    fig.add_vline(x=40, line_dash="dash", line_color="#EF9F27",
                  annotation_text="Ngưỡng theo dõi 40%")
    fig.update_layout(
        height=max(350, n_ml * 30), margin=dict(t=10,b=10,l=10,r=80),
        xaxis_title="Xác suất delay cao (%)", yaxis_title="",
        plot_bgcolor="white", paper_bgcolor="white",
    )
    st.plotly_chart(fig, width="stretch")

    st.subheader("Bảng chi tiết kết quả dự báo")
    ml_display = ml.copy()
    ml_display["Hành động"] = ml_display["avg_prob_high_delay_pct"].apply(
        lambda x: "🔴 Can thiệp ngay" if x >= 60 else
                  "🟡 Theo dõi tăng cường" if x >= 40 else
                  "🟢 Giám sát định kỳ" if x >= 20 else "⚪ Ổn định"
    )
    cols_show = ["airport","avg_prob_high_delay_pct","total_flights","Hành động"]
    if "airport_name" in ml_display.columns:
        cols_show.insert(1, "airport_name")
    st.dataframe(
        ml_display[cols_show].rename(columns={
            "airport": "Code", "airport_name": "Tên sân bay",
            "avg_prob_high_delay_pct": "Xác suất delay cao (%)",
            "total_flights": "Chuyến bay",
        }),
        width="stretch", hide_index=True,
    )


# ══════════════════════════════════════════════════════════════
# TRANG 5: KHUYẾN NGHỊ CHÍNH SÁCH
# ══════════════════════════════════════════════════════════════
elif page == "Khuyến nghị chính sách":
    st.title("Khuyến nghị chính sách")
    st.caption("Dựa trên kết quả phân tích Apache Spark + GBT Model")

    st.markdown("""
<div style="background:#fff8f0;border-left:4px solid #EF9F27;padding:12px 16px;border-radius:0 8px 8px 0;margin-bottom:20px">
<b>Câu hỏi nghiên cứu:</b> Sân bay và hãng bay nào có nguy cơ trễ cao nhất, vào thời điểm nào — và cơ quan quản lý có thể làm gì để giảm thiểu?
</div>
""", unsafe_allow_html=True)

    policies = [
        {
            "icon": "🏗️",
            "title": "Ưu tiên đầu tư hạ tầng",
            "badge": "🔴 Khẩn cấp",
            "badge_class": "badge-red",
            "details": [
                f"Sân bay có delay_rate > 20%: mở rộng gate, đường băng",
                f"Ưu tiên sân bay có lưu lượng lớn + delay cao",
                f"Giảm 10% delay toàn hệ thống = tiết kiệm ~${ov['cost_billion_usd']*0.1:.0f}B USD",
            ],
            "source": "Nguồn: Phân tích top airport (Phase 3 Spark)",
        },
        {
            "icon": "📅",
            "title": "Phân bổ nguồn lực theo mùa",
            "badge": "🟡 Quan trọng",
            "badge_class": "badge-amber",
            "details": [
                "Tăng slot kiểm soát không lưu (ATC) vào mùa hè (T6–T8)",
                "Thêm nhân sự sân bay trong peak months",
                "Ưu tiên bảo trì hạ tầng vào tháng thấp điểm",
                "Cảnh báo hành khách & hãng bay trước 30 ngày",
            ],
            "source": "Nguồn: Phân tích monthly/seasonal (Phase 3 Spark)",
        },
        {
            "icon": "📋",
            "title": "Giám sát hãng bay rủi ro cao",
            "badge": "🟡 Quan trọng",
            "badge_class": "badge-amber",
            "details": [
                "Delay_rate > 25%: yêu cầu kế hoạch cải thiện trong 90 ngày",
                "Delay_rate 18–25%: audit hàng quý, báo cáo nguyên nhân",
                "Delay_rate < 18%: xem xét trao chứng chỉ On-Time Excellence",
                "Công bố bảng xếp hạng hàng tháng → áp lực thị trường",
            ],
            "source": "Nguồn: Phân tích carrier risk (Phase 3 Spark SQL)",
        },
        {
            "icon": "🤖",
            "title": "Deploy hệ thống cảnh báo sớm ML",
            "badge": "🟢 Triển khai",
            "badge_class": "badge-green",
            "details": [
                "Deploy GBT model vào hệ thống monitoring thực tế",
                "Khi prob_high_delay > 60% → trigger Ground Delay Program",
                "Tích hợp Spark Streaming → cập nhật dự báo realtime",
                "Dashboard này là giao diện vận hành của hệ thống",
            ],
            "source": "Nguồn: GBT Classifier · Spark MLlib (Phase 5)",
        },
    ]

    for p in policies:
        with st.expander(f"{p['icon']} {p['title']}", expanded=True):
            st.markdown(f'<span class="{p["badge_class"]}">{p["badge"]}</span>', unsafe_allow_html=True)
            st.markdown("")
            for d in p["details"]:
                st.markdown(f"- {d}")
            st.caption(p["source"])

    st.divider()
    st.subheader("Tại sao Apache Spark là công cụ phù hợp?")
    col1, col2 = st.columns(2)
    with col1:
        st.markdown("""
| Tiêu chí | pandas | **Apache Spark** |
|---|---|---|
| Dataset > 500MB | MemoryError | ✅ Phân tán |
| GroupBy nhiều chiều | Chậm / crash | ✅ Song song |
| Streaming realtime | ❌ Không có | ✅ readStream |
| ML trên big data | Giới hạn RAM | ✅ MLlib |
| SQL interface | Không có | ✅ Spark SQL |
        """)
    with col2:
        st.success("""
**Lợi thế đo được:**
- Load CSV lớn: Spark nhanh hơn **3–5x** nhờ parallel I/O
- Aggregation: không bị giới hạn RAM
- Parquet vs CSV: đọc nhanh hơn **10–50x**
- MLlib: train trực tiếp trên Spark DataFrame
        """)