import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import numpy as np
from datetime import datetime, date
from sklearn.linear_model import LinearRegression

# ===================== 1. 頁面設定 =====================
st.set_page_config(page_title="全方位績效分析", layout="wide")
st.title("📊 全方位業務績效診斷系統")

try:
    import openpyxl
except ImportError:
    st.error("❌ 缺少套件：openpyxl，請執行 pip install openpyxl")
    st.stop()

# ===================== 2. 工具函式 =====================
def parse_date_robust(v):
    if pd.isna(v): return pd.NaT
    if isinstance(v, (pd.Timestamp, datetime)): return v.date()
    if isinstance(v, date): return v
    s = str(v).strip()
    digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) >= 8:
        try: return datetime.strptime(digits[:8], "%Y%m%d").date()
        except: pass
    if len(digits) >= 6:
        try: return datetime.strptime(digits[:6] + "01", "%Y%m%d").date()
        except: pass
    try: return pd.to_datetime(v).date()
    except: return pd.NaT

def parse_target_date_num(v):
    s = str(v).strip()
    if len(s) == 6:
        try: return datetime.strptime(s, "%Y%m").toordinal()
        except: pass
    return np.nan

def parse_date_num(v):
    if pd.isna(v): return np.nan
    s = str(v).strip(); digits = "".join(ch for ch in s if ch.isdigit())
    if len(digits) >= 8:
        try: return datetime.strptime(digits[:8], "%Y%m%d").toordinal()
        except: pass
    return np.nan

def int_to_yw(v):
    if pd.isna(v): return (np.nan, np.nan)
    v = int(v)
    return v // 100, v % 100

def weeks_diff(y1, w1, y2, w2):
    if pd.isna(y1) or pd.isna(w1) or pd.isna(y2) or pd.isna(w2): return np.nan
    try:
        d1 = date.fromisocalendar(int(y1), int(w1), 1)
        d2 = date.fromisocalendar(int(y2), int(w2), 1)
        return int((d2 - d1).days // 7)
    except: return np.nan

def iso_year_week(d):
    if pd.isna(d): return (np.nan, np.nan)
    iso = d.isocalendar()
    return (int(iso[0]), int(iso[1]))

def yw_to_int(y, w):
    if pd.isna(y) or pd.isna(w): return np.nan
    try: return int(f"{int(y)}{int(w):02d}")
    except: return np.nan

# ===================== 3. 核心運算 =====================

@st.cache_data
def process_data_final(file, threshold_x_error):
    try:
        if file.name.endswith('.csv'):
            df = pd.read_csv(file)
        else:
            df = pd.read_excel(file, engine='openpyxl')
    except Exception as e:
        st.error(f"讀取失敗: {e}")
        st.stop()
        
    dcp_col_name = "DCP定板" 
    if "DCP定版" in df.columns:
        dcp_col_name = "DCP定版"
    elif "DCP定板" in df.columns:
        dcp_col_name = "DCP定板"
        
    colmap = {
        "SALES_NAME": "SALES_NAME",
        "PRODUCT_NAME": "PRODUCT_NAME",
        "AREA_NAME": "AREA_NAME",
        "PP_GROUP_ID": "PP_GROUP_ID",
        "DONE_DATE": "DONE_YEAR_MON" if "DONE_YEAR_MON" in df.columns else "DONE_DATE",
        "BFC_QTY": "BFC_QTY",
        "SHIPMENT_QTY": "SHIPMENT_QTY",
        "DCP_DATE": dcp_col_name,
        "REQUEST_DATE": "REQUEST_DATE" 
    }
    
    dfn = pd.DataFrame()
    for t, s in colmap.items():
        if s in df.columns: dfn[t] = df[s]
        else: dfn[t] = np.nan
            
    dfn["BFC_QTY"] = pd.to_numeric(dfn["BFC_QTY"], errors="coerce").fillna(0)
    dfn["SHIPMENT_QTY"] = pd.to_numeric(dfn["SHIPMENT_QTY"], errors="coerce")
    dfn["DONE_DATE"] = dfn["DONE_DATE"].apply(parse_date_robust)
    dfn["DCP_DATE"] = dfn["DCP_DATE"].apply(parse_date_robust) 
    
    done_yw = dfn["DONE_DATE"].apply(iso_year_week)
    dfn["DONE_YW"] = [yw_to_int(y, w) for y, w in done_yw]
    
    if 'REQUEST_DATE' in df.columns:
        dfn['TARGET_DATE_NUM'] = df['REQUEST_DATE'].apply(parse_target_date_num)
        dfn['DONE_DATE_NUM'] = dfn["DONE_DATE"].apply(parse_date_num)
        dfn['WEEKS_BEFORE'] = (dfn['TARGET_DATE_NUM'] - dfn['DONE_DATE_NUM']) / 7
        dfn['BIAS_PCT'] = (dfn['BFC_QTY'] - dfn['SHIPMENT_QTY']) / dfn['SHIPMENT_QTY']
        dfn['BIAS_PCT'] = dfn['BIAS_PCT'].replace([np.inf, -np.inf], np.nan)
        dfn['ABS_PCT_ERR'] = dfn['BIAS_PCT'].abs()
        dfn['SINGLE_ACCURACY'] = (1 - dfn['ABS_PCT_ERR']).clip(0, 1)
        dfn['WB_BIN'] = dfn['WEEKS_BEFORE'].fillna(0).astype(int)
    
    df_cleaned = dfn[~dfn["SHIPMENT_QTY"].isna() & ~dfn["DONE_YW"].isna()].copy()
    df_cleaned.sort_values(["DONE_YW", "DONE_DATE"], inplace=True)
    
    GROUP_KEYS = ["SALES_NAME", "PRODUCT_NAME", "AREA_NAME", "PP_GROUP_ID", "REQUEST_DATE"]
    if df_cleaned["PP_GROUP_ID"].isna().all(): GROUP_KEYS.remove("PP_GROUP_ID")
    if df_cleaned["REQUEST_DATE"].isna().all(): GROUP_KEYS.remove("REQUEST_DATE")
    
    latest = df_cleaned.drop_duplicates(subset=GROUP_KEYS + ["DONE_DATE"], keep="last").copy()
    
    pred = latest["BFC_QTY"].astype(float)
    act = latest["SHIPMENT_QTY"].astype(float)
    latest["ABS_PCT_ERR"] = np.where(act==0, np.nan, (pred-act).abs()/act)
    latest["ACCURACY_SCORE"] = (1 - latest["ABS_PCT_ERR"]).clip(0, 1)

    def calc_metrics(g):
        g = g.sort_values("DONE_YW")
        if g.empty: return pd.Series()

        # ★★★ 關鍵修改：強制只看 DCP 定板後的資料 ★★★
        dcp_date = g.iloc[0]["DCP_DATE"] 
        
        # 1. 計算用資料集 (只取 >= DCP_DATE)
        # 這裡會過濾掉所有定板前的版本，反應速度和分數都基於此資料集
        g_calc = g[g["DONE_DATE"] >= dcp_date].copy() if pd.notna(dcp_date) else g.copy()
        
        if g_calc.empty:
             return pd.Series({
                "實際銷量": g.iloc[-1]["SHIPMENT_QTY"],
                "最終預測": g.iloc[-1]["BFC_QTY"],
                "版本總數": 0,
                "反應速度X": np.nan,
                "最終準確率Y": 0.0,
                "加權準確率_採購": 0.0,
                "PP分數": 0.0,
                "P1得分": 0.0,
                "P2得分": 0.0,
                "P3得分": 0.0,
                "DCP準確率": 0.0,
                "DCP後不準次數": 0,
                "DCP後版本數": 0,
                "DCP後不準率": 0.0
            })

        start_yw = g_calc.iloc[0]["DONE_YW"]
        sy, sw = int_to_yw(start_yw)
        actual_qty = g_calc.iloc[-1]["SHIPMENT_QTY"]
        final_forecast = g_calc.iloc[-1]["BFC_QTY"]
        version_count = len(g_calc)
        
        # 1. 製造指標 (反應速度)
        # 現在起點是 DCP 定板日，所以 0 代表定板當週就準
        bx = np.nan
        if actual_qty > 0:
            x_mask = g_calc["ABS_PCT_ERR"] <= threshold_x_error
            if x_mask.any():
                f = g_calc.loc[x_mask].iloc[0]
                fy, fw = int_to_yw(f["DONE_YW"])
                bx = weeks_diff(sy, sw, fy, fw)
        
        final_acc_pct = 0.0
        if actual_qty > 0:
            err = abs(final_forecast - actual_qty) / actual_qty
            final_acc_pct = max(0.0, 1.0 - err)

        # 2. 採購指標 (基於 DCP 後的表現)
        weighted_score_proc = 0.0
        weighted_score_pp = 0.0
        score_breakdown = {"p1":0, "p2":0, "p3":0}
        
        if actual_qty > 0:
            scores = g_calc["ACCURACY_SCORE"].values
            p1 = scores[0:8]; p2 = scores[8:16]; p3 = scores[16:]
            s1 = np.mean(p1) if len(p1) > 0 else 0.0
            s2 = np.mean(p2) if len(p2) > 0 else 0.0
            s3 = np.mean(p3) if len(p3) > 0 else 0.0
            
            w1, w2, w3 = 0.7, 0.2, 0.1
            weighted_score_proc = (s1 * w1) + (s2 * w2) + (s3 * w3)
            wp1, wp2, wp3 = 0.2, 0.7, 0.1
            weighted_score_pp = (s1 * wp1) + (s2 * wp2) + (s3 * wp3)
            score_breakdown = {"p1":s1, "p2":s2, "p3":s3}

        # 3. DCP 指標 (仍然可以算，雖然資料集已經濾過了)
        dcp_acc = 0.0
        inaccurate_count = 0
        dcp_total_count = len(g_calc)
        
        # 找 DCP 當週的版本 (g_calc 的第一筆通常就是 DCP 當週或之後的第一筆)
        # 為了保險起見，我們還是用原始 g 來找最接近 DCP 日期的那一版，以確保 DCP 準度是看定板當下的
        dcp_ver = g[g["DONE_DATE"] == dcp_date]
        if not dcp_ver.empty:
            dcp_fcst = dcp_ver.iloc[0]["BFC_QTY"]
            if actual_qty > 0:
                dcp_err = abs(dcp_fcst - actual_qty) / actual_qty
                dcp_acc = max(0.0, 1.0 - dcp_err)
        
        # 不準次數 (基於 g_calc)
        fails = g_calc[g_calc["ABS_PCT_ERR"] > threshold_x_error]
        inaccurate_count = len(fails)

        dcp_fail_rate = inaccurate_count / dcp_total_count if dcp_total_count > 0 else 0.0

        return pd.Series({
            "實際銷量": actual_qty,
            "最終預測": final_forecast,
            "版本總數": version_count,
            "反應速度X": bx,
            "最終準確率Y": final_acc_pct,
            "加權準確率_採購": weighted_score_proc,
            "PP分數": weighted_score_pp * 100,
            "P1得分": score_breakdown["p1"],
            "P2得分": score_breakdown["p2"],
            "P3得分": score_breakdown["p3"],
            "DCP準確率": dcp_acc,
            "DCP後不準次數": inaccurate_count,
            "DCP後版本數": dcp_total_count,
            "DCP後不準率": dcp_fail_rate
        })

    summary = latest.groupby(GROUP_KEYS, dropna=False).apply(calc_metrics).reset_index()
    return summary, df_cleaned

# ===================== 4. 介面呈現 =====================

uploaded_file = st.file_uploader("📂 請上傳 Excel 檔案", type=['xlsx', 'csv'])

if uploaded_file is not None:
    st.sidebar.header("👁️ 分析視角")
    view_mode = st.sidebar.radio("請選擇模式", [
        "1. 製造視角 (反應速度 vs 最終準確率)", 
        "2. 採購視角 (分數 vs 最終準確率)", 
        "3. 供應鏈視角 (反應速度 vs 分數)",
        "4. PP視角 (反應速度 vs PP分數)", 
        "5. 🎯 DCP專案視角 (DCP準度 vs 後續失誤)" 
    ])
    
    st.sidebar.markdown("---")
    st.sidebar.header("⚙️ 參數設定")
    
    cutoff_x = st.sidebar.slider("反應速度門檻 (週)", 4, 20, 8)
    cutoff_weighted = st.sidebar.slider("分數門檻 (%)", 50, 100, 75) / 100.0
    cutoff_y = st.sidebar.slider("最終準確率門檻 (%)", 50, 100, 80) / 100.0
    thr_error = st.sidebar.number_input("誤差認定 (0.2=20%)", 0.05, 0.5, 0.2)

    with st.spinner('🚀 運算中...'):
        df_res, df_raw = process_data_final(uploaded_file, thr_error)
        
    st.sidebar.markdown("---")
    st.sidebar.subheader("🔍 篩選資料")
    
    all_areas = sorted(df_res["AREA_NAME"].astype(str).unique())
    sel_area = st.sidebar.multiselect("地區", all_areas)
    df_s1 = df_res[df_res["AREA_NAME"].isin(sel_area)] if sel_area else df_res
    
    avail_sales = sorted(df_s1["SALES_NAME"].astype(str).unique())
    sel_sales = st.sidebar.multiselect("業務", avail_sales)
    df_s2 = df_s1[df_s1["SALES_NAME"].isin(sel_sales)] if sel_sales else df_s1
    
    if "REQUEST_DATE" in df_res.columns:
        all_req_dates = sorted(df_s2["REQUEST_DATE"].astype(str).unique())
        sel_req_date = st.sidebar.multiselect("目標月份 (REQUEST_DATE)", all_req_dates)
        if sel_req_date:
            df_s2 = df_s2[df_s2["REQUEST_DATE"].astype(str).isin(sel_req_date)]

    if "PP_GROUP_ID" in df_res.columns:
        avail_groups = sorted(df_s2["PP_GROUP_ID"].astype(str).unique())
        sel_group = st.sidebar.multiselect("產品群組", avail_groups)
        df_s3 = df_s2[df_s2["PP_GROUP_ID"].isin(sel_group)] if sel_group else df_s2
    else: df_s3 = df_s2
        
    avail_prod = sorted(df_s3["PRODUCT_NAME"].astype(str).unique())
    sel_prod = st.sidebar.multiselect("產品", avail_prod)
    df_show = df_s3[df_s3["PRODUCT_NAME"].isin(sel_prod)] if sel_prod else df_s3

    # ================= 視角邏輯與圖表 =================
    
    max_x = max(df_show["反應速度X"].max(), 20)
    if pd.isna(max_x): max_x=20
    df_show["Plot_X"] = df_show["反應速度X"].fillna(max_x + 2)

    chart_key = f"main_chart_{view_mode[:2]}" 
    fig = None
    
    # 模式 1: 製造視角
    if view_mode.startswith("1"):
        st.subheader("🏭 製造視角：反應速度 vs 最終準確率")
        st.info("目標：↖️ 左上角 (黃金區)。(計算範圍：DCP定板後)")
        
        def get_quad_mfg(row):
            x, y = row["反應速度X"], row["最終準確率Y"]
            x_pass = (pd.notna(x) and x <= cutoff_x)
            y_pass = (y >= cutoff_y)
            if x_pass and y_pass: return "1.黃金區 (快且準)"
            elif not x_pass and y_pass: return "2.保守區 (慢但準)"
            elif x_pass and not y_pass: return "3.賭徒區 (快但不準)"
            else: return "4.問題區 (慢且不準)"
            
        df_show["象限"] = df_show.apply(get_quad_mfg, axis=1)
        
        fig = px.scatter(
            df_show, x="Plot_X", y="最終準確率Y", color="象限",
            custom_data=["SALES_NAME", "PRODUCT_NAME", "REQUEST_DATE"],
            hover_data=["SALES_NAME", "PRODUCT_NAME", "REQUEST_DATE", "實際銷量"],
            color_discrete_map={"1.黃金區 (快且準)": "green", "2.保守區 (慢但準)": "orange", "3.賭徒區 (快但不準)": "purple", "4.問題區 (慢且不準)": "red"},
            labels={"Plot_X": "反應速度 (週)", "最終準確率Y": "最終準確率 (%)"}
        )
        fig.add_vline(x=cutoff_x, line_dash="dash", line_color="red")
        fig.add_hline(y=cutoff_y, line_dash="dash", line_color="red")
        fig.update_xaxes(range=[-1, max_x+5], title="反應速度 (週) -> 越左越好")
        fig.update_yaxes(range=[0, 1.1], tickformat=".0%", title="最終準確率 (%) -> 越上越好")

    # 模式 2: 採購視角
    elif view_mode.startswith("2"):
        st.subheader("🛒 採購視角：分數 vs 最終準確率")
        st.info("目標：↗️ 右上角 (模範生)。(計算範圍：DCP定板後)")
        
        def get_quad_proc(row):
            w_score = row["加權準確率_採購"]
            f_score = row["最終準確率Y"]
            x_pass = (w_score >= cutoff_weighted)
            y_pass = (f_score >= cutoff_y)
            if x_pass and y_pass: return "A. 模範生 (初期準+最後準)"
            elif not x_pass and y_pass: return "B. 補救型 (初期錯+最後準)"
            elif x_pass and not y_pass: return "C. 虎頭蛇尾 (初期準+最後錯)"
            else: return "D. 狀況外 (全錯)"
            
        df_show["象限"] = df_show.apply(get_quad_proc, axis=1)
        
        fig = px.scatter(
            df_show, x="加權準確率_採購", y="最終準確率Y", color="象限",
            custom_data=["SALES_NAME", "PRODUCT_NAME", "REQUEST_DATE"],
            hover_data=["SALES_NAME", "PRODUCT_NAME", "REQUEST_DATE", "實際銷量"],
            color_discrete_map={
                "A. 模範生 (初期準+最後準)": "green", 
                "B. 補救型 (初期錯+最後準)": "orange",
                "C. 虎頭蛇尾 (初期準+最後錯)": "red",
                "D. 狀況外 (全錯)": "gray"
            },
            labels={"加權準確率_採購": "分數", "最終準確率Y": "出貨準確率"}
        )
        
        fig.add_vline(x=cutoff_weighted, line_dash="dash", line_color="red")
        fig.add_hline(y=cutoff_y, line_dash="dash", line_color="red")
        fig.update_xaxes(range=[0, 1.1], tickformat=".0%", title="分數 (越右越好)")
        fig.update_yaxes(range=[0, 1.1], tickformat=".0%", title="最終出貨準確率 (越上越好)")

    # 模式 3: 供應鏈視角
    elif view_mode.startswith("3"):
        st.subheader("⚖️ 供應鏈視角：反應速度 vs 分數")
        st.info("目標：↖️ 左上角 (反應快且高分)。(計算範圍：DCP定板後)")
        
        def get_quad_sc(row):
            x_speed = row["反應速度X"]
            y_score = row["加權準確率_採購"] 
            x_pass = (pd.notna(x_speed) and x_speed <= cutoff_x)
            y_pass = (y_score >= cutoff_weighted)
            
            if x_pass and y_pass: return "1. 模範生 (快且高分)"
            elif not x_pass and y_pass: return "2. 穩重型 (慢但高分)"
            elif x_pass and not y_pass: return "3. 衝動型 (快但低分)"
            else: return "4. 落後型 (慢且低分)"
            
        df_show["象限"] = df_show.apply(get_quad_sc, axis=1)
        
        fig = px.scatter(
            df_show, x="Plot_X", y="加權準確率_採購", color="象限",
            custom_data=["SALES_NAME", "PRODUCT_NAME", "REQUEST_DATE"],
            hover_data=["SALES_NAME", "PRODUCT_NAME", "REQUEST_DATE", "實際銷量", "最終準確率Y"],
            color_discrete_map={
                "1. 模範生 (快且高分)": "green", 
                "2. 穩重型 (慢但高分)": "orange",
                "3. 衝動型 (快但低分)": "purple",
                "4. 落後型 (慢且低分)": "red"
            },
            labels={"Plot_X": "反應速度 (週)", "加權準確率_採購": "分數"}
        )
        
        fig.add_vline(x=cutoff_x, line_dash="dash", line_color="red")
        fig.add_hline(y=cutoff_weighted, line_dash="dash", line_color="red")
        fig.update_xaxes(range=[-1, max_x+5], title="反應速度 (週) -> 越左越好")
        fig.update_yaxes(range=[0, 1.1], tickformat=".0%", title="分數 -> 越上越好")

    # 模式 4: PP視角
    elif view_mode.startswith("4"):
        st.subheader("🏭 PP視角：反應速度 vs PP分數")
        st.info("目標：↖️ 左上角 (反應快且高分)。(計算範圍：DCP定板後)")
        
        def get_quad_pp(row):
            x_speed = row["反應速度X"]
            y_score = row["PP分數"] / 100.0
            x_pass = (pd.notna(x_speed) and x_speed <= cutoff_x)
            y_pass = (y_score >= cutoff_weighted)
            
            if x_pass and y_pass: return "1. 模範生 (快且高分)"
            elif not x_pass and y_pass: return "2. 穩重型 (慢但高分)"
            elif x_pass and not y_pass: return "3. 衝動型 (快但低分)"
            else: return "4. 落後型 (慢且低分)"
            
        df_show["象限"] = df_show.apply(get_quad_pp, axis=1)
        
        fig = px.scatter(
            df_show, x="Plot_X", y="PP分數", color="象限",
            custom_data=["SALES_NAME", "PRODUCT_NAME", "REQUEST_DATE"],
            hover_data=["SALES_NAME", "PRODUCT_NAME", "REQUEST_DATE", "實際銷量"],
            color_discrete_map={
                "1. 模範生 (快且高分)": "green", 
                "2. 穩重型 (慢但高分)": "orange",
                "3. 衝動型 (快但低分)": "purple",
                "4. 落後型 (慢且低分)": "red"
            },
            labels={"Plot_X": "反應速度 (週)", "PP分數": "PP分數 (0-100)"}
        )
        
        fig.add_vline(x=cutoff_x, line_dash="dash", line_color="red")
        fig.add_hline(y=cutoff_weighted*100, line_dash="dash", line_color="red")
        fig.update_xaxes(range=[-1, max_x+5], title="反應速度 (週) -> 越左越好")
        fig.update_yaxes(range=[0, 105], title="PP分數 -> 越上越好")

    # 模式 5: DCP專案視角
    elif view_mode.startswith("5"):
        st.subheader("🎯 DCP專案視角：不準次數 (柱狀) & DCP準度 (折線)")
        st.info("紅柱越低越好，藍線越高越好。X 軸依「不準次數」由高到低排列。")

        df_show["Item"] = df_show["SALES_NAME"] + " - " + df_show["PRODUCT_NAME"] + " (" + df_show["REQUEST_DATE"].astype(str) + ")"
        df_sorted = df_show.sort_values("DCP後不準次數", ascending=False).copy()
        
        custom_data_list = df_sorted[["SALES_NAME", "PRODUCT_NAME", "REQUEST_DATE"]].values.tolist()

        fig = go.Figure()
        
        # 1. 柱狀圖 (Bar)
        fig.add_trace(go.Bar(
            x=df_sorted["Item"],
            y=df_sorted["DCP後不準次數"],
            name="DCP後不準次數",
            marker_color="rgb(255, 100, 100)", 
            yaxis="y",
            customdata=custom_data_list,
            hovertemplate="<b>%{x}</b><br>不準次數: %{y}<extra></extra>"
        ))
        
        # 2. 折線圖 (Line)
        fig.add_trace(go.Scatter(
            x=df_sorted["Item"],
            y=df_sorted["DCP準確率"],
            name="DCP準確率",
            mode="lines+markers",
            marker=dict(size=8, color="blue"),
            line=dict(width=3, color="blue"),
            yaxis="y2",
            customdata=custom_data_list,
            hovertemplate="DCP準確率: %{y:.1%}<extra></extra>"
        ))
        
        fig.update_layout(
            xaxis=dict(title="業務 - 產品 - 目標月", tickangle=-45),
            yaxis=dict(title="不準次數 (紅柱)", showgrid=True, zeroline=True, side="left"),
            yaxis2=dict(title="DCP準確率 (藍線)", overlaying="y", side="right", range=[0, 1.1], tickformat=".0%", showgrid=False),
            legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
            hovermode="x unified",
            height=600
        )

    # 顯示圖表與鑽取
    if fig:
        selection = st.plotly_chart(fig, use_container_width=True, on_select="rerun", key=chart_key)
        
        if selection and len(selection["selection"]["points"]) > 0:
            try:
                point_data = selection["selection"]["points"][0]
                sel_sales = None
                sel_prod = None
                sel_req_date = None
                
                if "customdata" in point_data:
                    cdata = point_data["customdata"]
                    if len(cdata) >= 3:
                        sel_sales = cdata[0]
                        sel_prod = cdata[1]
                        sel_req_date = cdata[2]
                
                if sel_sales and sel_prod:
                    mask = (df_res["SALES_NAME"] == sel_sales) & \
                           (df_res["PRODUCT_NAME"] == sel_prod)
                    
                    if sel_req_date:
                        mask = mask & (df_res["REQUEST_DATE"] == sel_req_date)
                        
                    target_row = df_res[mask]
                    
                    if not target_row.empty:
                        selected_row = target_row.iloc[0]
                        sel_actual = selected_row["實際銷量"]
                        
                        st.markdown("---")
                        st.subheader(f"🔍 深度診斷：{sel_sales} - {sel_prod} ({sel_req_date})")
                        
                        col1, col2 = st.columns([2, 1])
                        
                        with col1:
                            # 歷史資料也用 REQUEST_DATE 篩選
                            mask_hist = (df_raw["SALES_NAME"] == sel_sales) & \
                                        (df_raw["PRODUCT_NAME"] == sel_prod)
                            if sel_req_date:
                                mask_hist = mask_hist & (df_raw["REQUEST_DATE"] == sel_req_date)
                                
                            history_df = df_raw[mask_hist].copy()
                            
                            # ★★★ 鑽取圖表也應用 DCP 定板過濾，以保持一致性 ★★★
                            dcp_date_val = history_df.iloc[0]["DCP_DATE"] if "DCP_DATE" in history_df.columns else None
                            
                            # 如果需要完全同步，可以把定板前的資料灰階顯示，或者加上垂直線區隔
                            # 這裡為了清楚，我們畫出所有歷史，但用垂直線標示「計算起點」
                            
                            history_df["DONE_DATE_STR"] = history_df["DONE_DATE"].apply(
                                lambda x: x.strftime("%Y/%m/%d") if pd.notna(x) else ""
                            )
                            
                            fig_hist = go.Figure()
                            fig_hist.add_trace(go.Scatter(
                                x=history_df["DONE_DATE_STR"], y=history_df["BFC_QTY"],
                                mode='lines+markers', name='預測量', line=dict(color='orange', width=3)
                            ))
                            fig_hist.add_trace(go.Scatter(
                                x=history_df["DONE_DATE_STR"], y=[sel_actual]*len(history_df),
                                mode='lines', name='實際出貨量', line=dict(color='green', dash='dash')
                            ))
                            
                            if pd.notna(dcp_date_val):
                                try:
                                    dcp_str = str(dcp_date_val)
                                    if len(dcp_str) == 10: 
                                        dcp_fmt = dcp_str.replace("-", "/")
                                        fig_hist.add_vline(x=dcp_fmt, line_dash="dot", line_color="blue", annotation_text="DCP定板 (計算起點)")
                                    elif isinstance(dcp_date_val, date):
                                        dcp_fmt = dcp_date_val.strftime("%Y/%m/%d")
                                        fig_hist.add_vline(x=dcp_fmt, line_dash="dot", line_color="blue", annotation_text="DCP定板 (計算起點)")
                                except: pass

                            fig_hist.update_layout(
                                title="預測版本演變史", 
                                xaxis_title="預測日期", 
                                yaxis_title="數量",
                                xaxis=dict(tickangle=-45)
                            )
                            st.plotly_chart(fig_hist, use_container_width=True, key=f"hist_{chart_key}")
                            
                        with col2:
                            st.markdown("### 📊 綜合指標成績")
                            
                            if view_mode.startswith("5"):
                                st.metric("DCP 版本準確率", f"{selected_row['DCP準確率']:.1%}")
                                st.metric("DCP 後不準次數", f"{selected_row['DCP後不準次數']:.0f} 次")
                            else:
                                st.metric("反應速度", f"{selected_row['反應速度X']:.0f} 週" if pd.notna(selected_row['反應速度X']) else "未達標")
                                st.metric("分數", f"{selected_row['加權準確率_採購']:.1%}")
                                st.metric("PP分數", f"{selected_row['PP分數']:.1f}")
                            
                                proc_val = selected_row['加權準確率_採購'] * 100
                                pp_val = selected_row['PP分數']
                                
                                if view_mode.startswith("3"): 
                                    st.metric("差異 (分數 - PP)", f"{proc_val - pp_val:.1f}")
                                elif view_mode.startswith("4"): 
                                    st.metric("差異 (PP - 分數)", f"{pp_val - proc_val:.1f}")
                            
                            final_acc = selected_row["最終準確率Y"]
                            if final_acc >= cutoff_y:
                                st.success(f"最終準確率: {final_acc:.1%} (Pass)")
                            else:
                                st.error(f"最終準確率: {final_acc:.1%} (Fail)")

                            if not view_mode.startswith("1") and not view_mode.startswith("5"):
                                st.divider()
                                st.info("註：分數權重僅計算 DCP 定板後的版本")
                                st.write(f"前 8 週: {selected_row['P1得分']:.1%}")
                                st.progress(selected_row['P1得分'])
                                st.write(f"9~16週: {selected_row['P2得分']:.1%}")
                                st.progress(selected_row['P2得分'])
                else:
                    st.warning("⚠️ 無法讀取該點資料，請嘗試點擊柱狀圖區域。")
            except Exception as e:
                st.error(f"發生未預期的錯誤: {e}")
        else:
            if fig and not view_mode.startswith("1"):
                 st.info("👆 點擊圖上的點可查看詳細歷史曲線")

    st.markdown("---")
    st.subheader("📋 資料明細")
    df_table = df_show.drop(columns=["Plot_X", "象限", "最終狀態", "BIAS_PCT", "ABS_PCT_ERR", "SINGLE_ACCURACY", "WB_BIN", "ACCURACY_SCORE", "DCP象限", "Item"], errors="ignore").copy()
    for c in ["最終準確率Y", "加權準確率_採購", "命中率", "平均偏差", "DCP準確率", "DCP後不準率"]:
        if c in df_table.columns: df_table[c] = df_table[c].apply(lambda x: f"{x:.1%}")
    if "PP分數" in df_table.columns:
        df_table["PP分數"] = df_table["PP分數"].apply(lambda x: f"{x:.1f}")
        
    st.dataframe(df_table, use_container_width=True)

else:
    st.info("請上傳 Excel 檔案")