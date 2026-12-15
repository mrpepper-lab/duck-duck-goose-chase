# --------------------------- APP IMPORTS AND DATA ---------------------------
import copy
import hashlib
import io
import json
import uuid
import zipfile
from datetime import datetime, timezone

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from dash import Dash, html, dcc, Input, Output, State, ALL, ctx, no_update, Patch

# Load the same published NASA RadLab sample as Milestone 1.
DATA_URL = "https://docs.google.com/spreadsheets/d/e/2PACX-1vT_rPz5TWbCCePpWh5o8lFhYQbWWZAyyPOVu2fs1hOCiSG8pQBRfyZ0mMwfJSpZrA_06Aq03xSpUnal/pub?output=csv"
df = pd.read_csv(DATA_URL)
original_columns = list(df.columns)
df["Date"] = pd.to_datetime(df["Date"], utc=True)
df = df.sort_values("Date", kind="stable").reset_index(drop=True)
df["record_id"] = df.index
record_index = df.set_index("record_id", drop=False)
valid_ids = set(int(x) for x in df.record_id)

# Fingerprint the source so saved IDs cannot silently point at different readings.
dataset_fingerprint = hashlib.sha256(df.to_csv(index=False).encode()).hexdigest()
SCHEMA_VERSION = 1
selection_gap = pd.Timedelta(seconds=90)
selection_padding = pd.Timedelta(seconds=8)

# --------------------------- VISUAL DESIGN TOKENS ---------------------------
instrument_colors = {"SPACEDOS02A-F": "#50D3E2", "DosTel2": "#CA68C0"}
chart_names = {"dose-time": "Radiation Dose Rate over Time", "ground-track": "ISS Ground Track", "geomagnetic": "Geomagnetic Conditions (L vs B)"}
chart_ids = list(chart_names)
page_background = "#1E1F20"
panel_background = "#101112"
card_background = "#292C2D"
secondary_text = "#B6BBBB"
selection_accent = "#E6F676"
selection_fill = "rgba(230,246,118,0.16)"
candidate_accent = "#D5D7D7"

# --------------------------- RECORD AND TIME-WINDOW HELPERS ---------------------------
def now_utc():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def new_id():
    return uuid.uuid4().hex


def get_record_id(value):
    # Plotly Express supplies arrays; Scattergeo may supply a single value.
    if isinstance(value, (list, tuple)) or getattr(value, "ndim", 0) > 0:
        if len(value) == 0:
            return None
        value = value[0]
    try:
        result = int(value)
        return result if result in valid_ids else None
    except (TypeError, ValueError, OverflowError):
        return None


def clean_ids(ids):
    return sorted({int(i) for i in ids if isinstance(i, (int, float)) and i in valid_ids})


def rows_for(ids):
    return record_index.loc[clean_ids(ids)].copy() if ids else df.iloc[0:0].copy()


def make_windows(ids):
    # Group selected records by gaps greater than 90 seconds, not orbital boundaries.
    rows = rows_for(ids).sort_values("Date")
    if rows.empty:
        return []
    groups = rows["Date"].diff().gt(selection_gap).cumsum()
    windows = []
    for _, readings in rows.groupby(groups, sort=True):
        record_ids = clean_ids(readings.record_id.tolist())
        key = hashlib.sha1(json.dumps(record_ids).encode()).hexdigest()[:16]
        windows.append({"id": key, "ids": record_ids, "start": readings.Date.min().isoformat(), "end": readings.Date.max().isoformat(), "included": True})
    return windows


def find_time_bands(selected_rows):
    # Retain the original time-band concept for the coordinated time series.
    return [(pd.Timestamp(w["start"]), pd.Timestamp(w["end"])) for w in make_windows(selected_rows.record_id.tolist())]


def included_ids(collection):
    if not collection:
        return []
    return clean_ids([i for w in collection.get("windows", []) if w["included"] for i in w["ids"]])


def all_ids(collection):
    return clean_ids([i for w in (collection or {}).get("windows", []) for i in w["ids"]])


def visible_ids(ids, instruments):
    return rows_for(ids).loc[lambda r: r.instrument.isin(instruments), "record_id"].astype(int).tolist()


def empty_candidate():
    return {"windows": [], "annotations": [], "source": None, "geometry": {}}


def initial_workspace():
    return {"page": "dashboard", "candidate": empty_candidate(), "working": None, "point": None, "selection_epoch": "initial"}


def annotation_relevant(note, ids, windows=None):
    # A free-standing time note is valid within an included time window.
    anchor_ids = note.get("record_ids", [])
    if anchor_ids:
        return bool(set(anchor_ids) & set(ids))
    if note.get("anchor_type") == "time":
        try:
            timestamp = pd.Timestamp(note["anchor_reference"]["time"])
            return any(pd.Timestamp(w["start"]) <= timestamp <= pd.Timestamp(w["end"]) for w in (windows or make_windows(ids)) if w.get("included", True))
        except (KeyError, ValueError, TypeError):
            return False
    return False


def active_notes(collection):
    ids = included_ids(collection)
    return [n for n in (collection or {}).get("annotations", []) if annotation_relevant(n, ids, collection.get("windows", []))]


def snapshot(collection, name=None, description=None, identity=None):
    # Commit only included measurements and annotations into a saved snapshot.
    timestamp = now_utc()
    result = {
        "id": identity or collection.get("id") or new_id(),
        "name": name if name is not None else collection.get("name", "Investigation"),
        "description": description if description is not None else collection.get("description", ""),
        "created_at": collection.get("created_at", timestamp), "modified_at": timestamp,
        "dataset_fingerprint": dataset_fingerprint, "schema_version": SCHEMA_VERSION,
        "windows": make_windows(included_ids(collection)),
        "annotations": copy.deepcopy(active_notes(collection)),
        "selection_sources": [{**copy.deepcopy(source), "record_ids": clean_ids(set(source.get("record_ids", [])) & set(included_ids(collection)))} for source in collection.get("selection_sources", []) if set(source.get("record_ids", [])) & set(included_ids(collection))],
        "example": collection.get("example", False),
    }
    return result


def compatible(item):
    return item.get("dataset_fingerprint") == dataset_fingerprint and item.get("schema_version") == SCHEMA_VERSION


def lookup(saved, key):
    return next((i for i in saved if i.get("id") == key), None)


def dirty(workspace, saved):
    working = workspace.get("working")
    if not working:
        return False
    base = lookup(saved, working["id"])
    if not base:
        return True
    return any(working.get(k) != base.get(k) for k in ("name", "description", "windows", "annotations", "selection_sources"))


def note_record_anchor(record_id):
    row = record_index.loc[record_id]
    return {"record_id": int(record_id), "time": row.Date.isoformat(), "instrument": row.instrument,
            "dose_rate": float(row.absorbed_dose_rate), "B": float(row.b), "L": float(row.l),
            "latitude": float(row.latitude), "longitude": float(row.longitude)}


def make_note(text, source, kind, anchor, ids, existing=None):
    return {"id": existing["id"] if existing else new_id(), "note": text, "source_chart": source,
            "anchor_type": kind, "anchor_reference": anchor, "record_ids": clean_ids(ids),
            "created_at": existing["created_at"] if existing else now_utc(), "modified_at": now_utc()}


def make_candidate(ids, source, geometry=None):
    return {"windows": make_windows(ids), "annotations": [], "source": source, "geometry": geometry or {}}


def merge_candidate(working, candidate):
    # Union the included evidence and retain reversibly excluded working records.
    additions = set(included_ids(candidate))
    combined = set(included_ids(working)) | additions
    excluded = set(all_ids(working)) - combined
    working["windows"] = make_windows(list(combined)) + [dict(w, included=False) for w in make_windows(list(excluded))]
    working["windows"].sort(key=lambda w: (w["start"], not w["included"], w["id"]))
    known = {n["id"] for n in working["annotations"]}
    working["annotations"].extend(copy.deepcopy(n) for n in active_notes(candidate) if n["id"] not in known)
    working.setdefault("selection_sources", []).append({"chart": candidate.get("source"), "geometry": candidate.get("geometry", {}), "record_ids": sorted(additions)})


# --------------------------- THREE REAL-DATA EXAMPLE INVESTIGATIONS ---------------------------
def seed_investigations():
    # Generate examples from the real sample, using transparent exploratory rules.
    examples = []
    specifications = [
        ("example-peaks", "Recurring radiation peaks", "Explore separated periods of elevated recorded dose rate.", "dose-time", df.absorbed_dose_rate >= df.absorbed_dose_rate.quantile(.93), "These are high readings in this sample. Inspect the geographic and geomagnetic context and the spacing between windows."),
        ("example-field", "Weak magnetic field conditions", "Explore observations in the lowest decile of recorded magnetic field strength.", "geomagnetic", df.b <= df.b.quantile(.10), "This selection uses the sample's lowest 10% of B values. Does its geographic context suggest a relationship with elevated dose rates?"),
    ]
    # Choose a measured interval surrounding a high reading with both instruments present.
    peak_time = df.loc[df.absorbed_dose_rate.idxmax(), "Date"]
    overlap = (df.Date >= peak_time - pd.Timedelta(minutes=5)) & (df.Date <= peak_time + pd.Timedelta(minutes=5))
    if df.loc[overlap, "instrument"].nunique() < 2:
        for timestamp in df.loc[df.instrument == "DosTel2", "Date"]:
            trial = (df.Date >= timestamp - pd.Timedelta(minutes=5)) & (df.Date <= timestamp + pd.Timedelta(minutes=5))
            if df.loc[trial, "instrument"].nunique() == 2:
                overlap = trial
                break
    specifications.append(("example-instruments", "Instrument measurement differences", "Examine both instruments during a shared interval.", "dose-time", overlap, "Toggle the instruments to examine differences in sampling density and recorded dose rate. These are not time-weighted exposure estimates."))
    for key, name, description, source, mask, text in specifications:
        ids = df.loc[mask, "record_id"].astype(int).tolist()
        if not ids:
            continue
        candidate = make_candidate(ids, source)
        candidate["annotations"].append(make_note(text, source, "range", {"record_ids": ids}, ids))
        peak_id = int(rows_for(ids).absorbed_dose_rate.idxmax())
        candidate["annotations"].append(make_note("Highest recorded dose rate within this example selection. Explore its context rather than assuming a cause.", "dose-time", "point", note_record_anchor(peak_id), [peak_id]))
        item = snapshot(candidate, name, description, key)
        item["example"] = True
        item["selection_sources"] = [{"chart": source, "geometry": {}, "record_ids": ids}]
        examples.append(item)
    return examples


# --------------------------- BASE FIGURES FROM MILESTONE 1 ---------------------------
fig_time = px.scatter(df, x="Date", y="absorbed_dose_rate", color="instrument", color_discrete_map=instrument_colors,
                      custom_data=["record_id"], labels={"Date": "Time (UTC)", "absorbed_dose_rate": "Absorbed dose rate (μGy/h)", "instrument": "Instrument"},
                      title=chart_names["dose-time"], template="plotly_dark")
fig_time.update_traces(mode="lines+markers", line=dict(width=1.5), marker=dict(size=4, opacity=.75))
fig_time.update_layout(dragmode="select", selectdirection="h", hovermode="closest")

fig_ground = go.Figure()
for instrument, readings in df.groupby("instrument"):
    readings = readings.sort_values("Date")
    fig_ground.add_trace(go.Scattergeo(lon=readings.longitude, lat=readings.latitude, mode="lines+markers", name=instrument,
                                     line=dict(color=instrument_colors[instrument], width=1.5),
                                     marker=dict(color=instrument_colors[instrument], size=3, opacity=.75), customdata=readings.record_id.tolist()))
fig_ground.update_geos(projection_type="equirectangular", showland=True, landcolor="#303436", showocean=True, oceancolor=panel_background,
                       showcoastlines=True, coastlinecolor="#555B5E", showcountries=True, countrycolor="#454A4D", bgcolor=panel_background,
                       lataxis=dict(range=[-65, 65]))
fig_ground.update_layout(title=chart_names["ground-track"], template="plotly_dark", dragmode="lasso")

fig_geomagnetic = px.scatter(df, x="b", y="l", color="instrument", color_discrete_map=instrument_colors,
                             custom_data=["record_id"], labels={"b": "Magnetic field strength, B (nT)", "l": "L-shell parameter", "instrument": "Instrument"},
                             title=chart_names["geomagnetic"], template="plotly_dark")
fig_geomagnetic.update_traces(marker=dict(size=5, opacity=.75))
fig_geomagnetic.update_layout(dragmode="lasso", hovermode="closest")

BASE_FIGURES = {"dose-time": fig_time, "ground-track": fig_ground, "geomagnetic": fig_geomagnetic}

# Send record IDs as strings so Dash receives them in selection and click events.
for figure in BASE_FIGURES.values():
    for trace in figure.data:
        trace.customdata = [str(get_record_id(value)) for value in trace.customdata]


# --------------------------- COORDINATED CHART RENDERING ---------------------------
def base_hover_text(record_id):
    row = record_index.loc[record_id]
    text = (f"<b>{row.instrument}</b><br>{row.Date.strftime('%Y-%m-%d %H:%M:%S UTC')}"
            f"<br>Dose rate: {row.absorbed_dose_rate:.2f} μGy/h<br>B: {row.b:,.0f} nT · L: {row.l:.3f}"
            f"<br>Latitude: {row.latitude:.2f}° · Longitude: {row.longitude:.2f}°")
    return text


# Format the immutable measurement labels once at startup.
BASE_HOVER_TEXT = {i: base_hover_text(i) for i in valid_ids}


def hover_text(record_id, notes=None):
    text = BASE_HOVER_TEXT[record_id]
    if notes:
        from html import escape
        text += "<br><br>" + "<br>".join(f"<b>Note:</b> {escape(n['note'])}" for n in notes)
    return text


def overlay_points(fig, chart, ids, color, symbol, size, notes_by_id=None, annotation=False, instrument_fill=False):
    # Hollow markers retain the underlying instrument color.
    readings = rows_for(ids)
    if readings.empty:
        return
    ids = readings.record_id.astype(int).tolist()
    custom = [[str(i), (notes_by_id or {}).get(i, [{}])[0].get("id", "")] for i in ids]
    # Use instrument-colored fills for evidence and reserve yellow for its fine outline.
    fill = [instrument_colors[x] for x in readings.instrument] if instrument_fill else color
    symbols = ["circle" if x == "SPACEDOS02A-F" else "diamond" for x in readings.instrument] if instrument_fill else symbol
    args = dict(mode="markers", showlegend=False, customdata=custom,
                marker=dict(color=fill, symbol=symbols, size=size, line=dict(color=color, width=(.8 if color==selection_accent else 0) if instrument_fill else 1.4), opacity=1),
                hovertext=[hover_text(i, (notes_by_id or {}).get(i)) for i in ids], hovertemplate="%{hovertext}<extra></extra>",
                selected=dict(marker=dict(opacity=1)), unselected=dict(marker=dict(opacity=1)))
    if chart == "ground-track":
        fig.add_trace(go.Scattergeo(lon=readings.longitude, lat=readings.latitude, **args))
    elif chart == "dose-time":
        fig.add_trace(go.Scatter(x=readings.Date, y=readings.absorbed_dose_rate, **args))
    else:
        fig.add_trace(go.Scatter(x=readings.b, y=readings.l, **args))


def render_figure(chart, workspace, instruments):
    candidate, working = workspace["candidate"], workspace.get("working")
    candidate_ids = visible_ids(included_ids(candidate), instruments)
    evidence_ids = visible_ids(included_ids(working), instruments)
    candidate_set, evidence_set = set(candidate_ids), set(evidence_ids)
    notes = active_notes(candidate) + active_notes(working)
    fig = go.Figure(BASE_FIGURES[chart])
    # Preserve view ranges when evidence or annotations change.
    fig.update_layout(autosize=True, height=None, width=None, uirevision=chart, selectionrevision=hashlib.sha1(json.dumps([candidate_ids,evidence_ids,workspace.get("selection_epoch", "initial")]).encode()).hexdigest(),
                      paper_bgcolor=panel_background, plot_bgcolor=panel_background, font=dict(color=candidate_accent),
                      showlegend=False, title=None, selections=[], margin=dict(l=55 if chart != "ground-track" else 0, r=12, t=12, b=45 if chart != "ground-track" else 0),
                      hoverlabel=dict(bgcolor="#292C2D", font=dict(color="#FFFFFF", size=12)))
    if chart != "ground-track":
        fig.update_xaxes(automargin=True, gridcolor="#3B3F3F")
        fig.update_yaxes(automargin=True, gridcolor="#3B3F3F")
    if chart == "dose-time":
        fig.update_layout(activeselection=dict(fillcolor="rgba(213,215,215,.08)", opacity=1), newselection=dict(line=dict(color=candidate_accent, dash="dash")))
    # Show every enabled instrument, keeping its original trace encoding.
    for trace in fig.data:
        trace.visible = trace.name in instruments
        trace.opacity = .5 if chart != "dose-time" and (candidate_set or evidence_set) else 1
        ids = [get_record_id(v) for v in trace.customdata]
        trace.hovertext = [hover_text(i) for i in ids]
        trace.hovertemplate = "%{hovertext}<extra></extra>"
        # Native lasso opacity must not compete with the coordinated evidence overlay.
        if trace.type in ("scatter", "scattergl", "scattergeo"):
            trace.selectedpoints = None
            trace.selected = dict(marker=dict(opacity=.75))
            trace.unselected = dict(marker=dict(opacity=.75))
        if trace.type == "scatter" and trace.mode == "lines+markers":
            trace.line.dash = "solid" if trace.name == "SPACEDOS02A-F" else "dot"
        if trace.type == "scatter" and trace.mode == "markers":
            trace.marker.symbol = "circle" if trace.name == "SPACEDOS02A-F" else "diamond"
        if trace.type == "scattergeo":
            trace.marker.symbol = "circle" if trace.name == "SPACEDOS02A-F" else "diamond"
    # Time windows use solid evidence bands and dashed candidate boundaries.
    if chart == "dose-time":
        for ids, color, fill, dash in [(evidence_ids, selection_accent, selection_fill, "solid"), (candidate_ids, candidate_accent, "rgba(213,215,215,.035)", "dash")]:
            for start, end in find_time_bands(rows_for(ids)):
                fig.add_vrect(x0=start-selection_padding, x1=end+selection_padding, fillcolor=fill,
                              line=dict(color=color, width=1, dash=dash), layer="below")
    # Keep instrument colors legible; use only a fine outline for investigation evidence.
    if chart != "dose-time":
        overlay_points(fig, chart, sorted(candidate_set-evidence_set), candidate_accent, "circle", 5 if chart=="ground-track" else 7, instrument_fill=True)
        overlay_points(fig, chart, evidence_ids, selection_accent, "circle", 5 if chart=="ground-track" else 7, instrument_fill=True)
    # A range note uses a representative actual observation, not an invented reading.
    from html import escape
    note_points = {}
    for note in notes:
        note_ids = set(note.get("record_ids", []))
        relevant = sorted(note_ids & (candidate_set | evidence_set))
        if relevant:
            representative = relevant[len(relevant)//2]
            note_points.setdefault(representative, []).append(note)
        elif note.get("anchor_type") == "time" and chart == "dose-time":
            timestamp = note["anchor_reference"]["time"]
            # A timestamp marker uses an auxiliary axis so it cannot imply a dose value.
            fig.update_layout(yaxis2=dict(overlaying="y", range=[0, 1.15], visible=False, fixedrange=True))
            fig.add_trace(go.Scatter(x=[timestamp], y=[1], yaxis="y2", mode="markers", marker=dict(color=selection_accent, symbol="triangle-down", size=10),
                                     customdata=[[None, note["id"]]], hovertext=[f"{timestamp}<br>{escape(note['note'])}"], hovertemplate="%{hovertext}<extra></extra>", showlegend=False))
    overlay_points(fig, chart, list(note_points), selection_accent, "square-open", 13, note_points, True)
    if not instruments:
        fig.add_annotation(text="No instruments enabled", x=.5, y=.5, xref="paper", yref="paper", showarrow=False)
    return fig


# --------------------------- RESPONSIVE PAGE STYLING ---------------------------
CSS = """
:root { --unit:6px; --page-pad:36px; --gap:24px; --pad:12px; --radius:12px; --card-gap:6px; --page:#1E1F20; --panel:#101112; --card:#292C2D; --text:#D5D7D7; --muted:#B6BBBB; --accent:#E6F676; }
* { box-sizing:border-box; } html, body { margin:0; background:var(--page); color:var(--text); font:14px/1.45 'Segoe UI',Arial,sans-serif; }
body { overflow-x:hidden; } h1,h2,h3,h4,p { margin:0; } h1 { font-size:clamp(22px,2.2vw,32px); font-weight:300; } h2,h3 { font-weight:500; } h4 { margin:12px 0 0; font-weight:500; } p { margin:6px 0; } a { color:var(--accent); }
button,input,textarea { font:inherit; } button { background:#3B3F3F; color:var(--text); border:1px solid #595E5F; border-radius:6px; padding:6px 12px; cursor:pointer; } button:hover { background:#595E5F; } button:disabled { opacity:.45; cursor:not-allowed; } button.primary { background:var(--accent); color:var(--panel); border-color:var(--accent); font-weight:600; } button.primary:hover { background:#F0FAA8; } button:focus-visible,input:focus-visible,textarea:focus-visible,summary:focus-visible { outline:2px solid var(--accent); outline-offset:3px; }
input[type=text],textarea { width:100%; background:#202223; border:1px solid #595E5F; border-radius:6px; padding:12px; color:var(--text); } input[type=checkbox] { accent-color:var(--accent); width:16px; height:16px; vertical-align:middle; }
.app-shell { padding:var(--page-pad); min-height:100dvh; display:flex; flex-direction:column; gap:12px; } .app-header { display:flex; flex-wrap:wrap; align-items:center; justify-content:space-between; gap:12px; } .muted { color:var(--muted); font-size:12px; } .nav,.actions,.legend { display:flex; align-items:center; flex-wrap:wrap; gap:6px; } .nav button { border:0; background:transparent; padding:12px; } .nav button.active { border-bottom:2px solid var(--accent); color:var(--accent); border-radius:0; }
.workspace { display:grid; grid-template-columns:minmax(0, 2.1fr) minmax(320px, 1fr); gap:var(--gap); min-height:0; } .desktop-view { display:flex; flex-direction:column; flex:1; min-height:0; gap:12px; } .chart-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); grid-template-rows:minmax(0,1fr) minmax(0,1fr); gap:var(--gap); min-width:0; min-height:0; } .chart-card { min-width:0; min-height:0; background:var(--panel); border-radius:var(--radius); padding:var(--pad); display:flex; flex-direction:column; gap:6px; } .chart-card h3 { text-align:center; font-size:15px; } .chart-time { grid-column:1/-1; } .chart-graph { flex:1; min-height:0; min-width:0; width:100%; } .chart-caption { font-size:12px; color:var(--muted); margin:0; } .chart-caption p { margin:0; } .details-panel { background:var(--panel); border-radius:var(--radius); padding:var(--pad); min-height:0; min-width:0; display:flex; flex-direction:column; gap:12px; } .details-header { display:flex; align-items:center; justify-content:space-between; gap:6px; } .details-scroll { min-height:0; flex:1; overflow:auto; scrollbar-width:thin; scrollbar-color:#595E5F #101112; padding-right:6px; } .details-footer { display:flex; flex-wrap:wrap; gap:6px; align-items:center; } .stat-grid { display:grid; grid-template-columns:repeat(2,minmax(0,1fr)); gap:6px; } .stat-card,.window-card,.note-card,.investigation-card { background:var(--card); border-radius:6px; padding:12px; margin:6px 0; overflow-wrap:anywhere; } .stat-card { margin:0; } .stat-card .value { font-size:15px; color:#fff; } .window-card { border-left:2px dashed var(--muted); } .window-card.evidence { border-left:2px solid var(--accent); } .window-card.excluded { opacity:.63; } .window-head { display:flex; align-items:flex-start; gap:6px; } .window-head button { flex-shrink:0; padding:3px 6px; background:transparent; border:0; font-size:18px; line-height:1.15; } .window-head details { flex:1; min-width:0; } summary { cursor:pointer; } .note-card { border-left:2px solid var(--accent); white-space:pre-wrap; } .note-card.excluded { opacity:.6; } .point-card { border:1px solid #595E5F; border-radius:6px; padding:12px; margin:6px 0; } .section-line { border:0; border-top:1px solid #3B3F3F; margin:12px 0; } .legend { justify-content:center; gap:18px; font-size:12px; } .legend-swatch { display:inline-block; width:18px; height:3px; margin:0 6px; vertical-align:middle; } .legend-evidence,.legend-candidate { display:inline-block; width:18px; height:12px; vertical-align:middle; margin-right:6px; } .legend-evidence { border:1px solid var(--accent); background:rgba(230,246,118,.16); } .legend-candidate { border:1px dashed var(--text); } .legend-note { display:inline-block; width:10px; height:10px; border:2px solid var(--accent); margin-right:6px; vertical-align:middle; } .feedback { min-height:18px; font-size:12px; color:var(--accent); } .investigations-list { display:grid; grid-template-columns:repeat(auto-fit,minmax(min(100%,360px),1fr)); gap:24px; } .investigation-card { background:var(--panel); padding:24px; margin:0; display:flex; flex-direction:column; gap:6px; } .investigation-card .actions { margin-top:auto; padding-top:12px; } .dialog-backdrop { position:fixed; inset:0; background:rgba(0,0,0,.68); z-index:1000; display:flex; align-items:center; justify-content:center; padding:24px; } .dialog { width:min(100%,540px); max-height:90dvh; overflow:auto; background:var(--panel); border:1px solid #595E5F; border-radius:12px; padding:24px; display:flex; flex-direction:column; gap:12px; } .dialog label { display:block; margin:6px 0; } .dialog textarea { min-height:96px; resize:vertical; } .notice { padding:12px; border:1px solid #595E5F; border-radius:6px; }
@media (min-width:1200px) { .app-shell { height:100dvh; min-height:690px; } .desktop-view { flex:1; } .workspace { flex:1; min-height:510px; } .chart-grid,.details-panel { height:100%; } }
@media (min-width:1800px) { .workspace { grid-template-columns:minmax(0,1.85fr) minmax(440px,1fr); } }
@media (max-width:1199px) { .workspace { grid-template-columns:minmax(0,1fr); } .chart-grid { grid-template-rows:auto auto; } .chart-graph { height:310px; flex:none; } .chart-time .chart-graph { height:340px; } .details-scroll { overflow:visible; padding:0; } .details-panel { height:auto; } }
@media (max-width:799px) { :root { --page-pad:18px; --gap:24px; } .chart-grid { grid-template-columns:minmax(0,1fr); grid-template-rows:auto; } .chart-time { grid-column:auto; } .chart-graph,.chart-time .chart-graph { height:300px; } .app-header { align-items:flex-start; flex-direction:column; } .legend { justify-content:flex-start; } }
/* Preserve readable chart heights when the workspace wraps or the screen is short. */
@media (min-width:1200px) {
    .app-shell { min-height:840px; }
    .workspace { min-height:660px; }
    .chart-graph { min-height:240px; }
}
@media (max-width:1199px) {
    .desktop-view { flex:0 0 auto; min-height:auto; }
    .workspace { flex:none; align-items:start; }
    .chart-grid { height:auto; grid-template-rows:auto auto; grid-auto-rows:auto; }
    .chart-card { height:auto; min-height:372px; }
    .chart-time { min-height:396px; }
    .chart-graph { flex:0 0 312px; height:312px !important; min-height:312px; }
    .chart-time .chart-graph { flex-basis:336px; height:336px !important; min-height:336px; }
    .details-panel { height:auto; min-height:0; }
    .details-scroll { flex:none; overflow:visible; }
}
@media (max-width:799px) {
    .chart-grid { grid-template-rows:auto; }
}
/* Final release: page header, local feedback and predictable action layouts. */
.app-header { flex-direction:column; align-items:flex-start; justify-content:flex-start; gap:6px; }
.nav { gap:48px; }
.nav button { padding:6px 0; border:0; border-bottom:2px solid transparent; border-radius:0; }
.nav button.active { border-bottom-color:var(--accent); }
.details-panel { gap:6px; }
.details-scroll > h4:first-child { margin-top:0; }
.details-scroll > .section-line:first-child { display:none; }
.section-line { margin:6px 0; }
.chart-caption { font-size:13px; }
button:disabled, button.primary:disabled, button.primary:disabled:hover { opacity:1; background:#292C2D; color:#777C7D; border-color:#3B3F3F; cursor:not-allowed; }
.details-footer > button:only-child { flex:1; }
.feedback { background:#33391D; color:var(--accent); border:1px solid #929C4C; border-radius:6px; padding:6px 12px; min-height:0; overflow-wrap:anywhere; }
.feedback:empty { display:none; }
.investigations-header { display:flex; align-items:center; justify-content:space-between; flex-wrap:wrap; gap:12px; margin-bottom:12px; }
#investigations-view > .feedback { margin-bottom:12px; }
.investigation-card { border-radius:var(--radius); }
.investigation-actions { margin-top:auto; padding-top:12px; display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:6px; }
.investigation-actions > .primary { grid-column:1/-1; }
.investigation-actions > button { width:100%; min-width:0; padding:6px; overflow-wrap:anywhere; }
"""

# --------------------------- DASH PAGE LAYOUT ---------------------------
app = Dash(__name__, title="Duck, Duck, Goose Chase", suppress_callback_exceptions=True)
server = app.server
# Embed CSS so the notebook and standalone deployment share the same styling.
app.index_string = app.index_string.replace("</head>", "<style>" + CSS + "</style></head>")


def action(label, name, key="", primary=False, disabled=False, **kwargs):
    return html.Button(label, id={"type":"action", "action":name, "key":str(key)}, n_clicks=0,
                       className="primary" if primary else "", disabled=disabled, **kwargs)


def chart_card(chart, caption, extra_class=""):
    return html.Section([html.H3(chart_names[chart]), dcc.Graph(id=chart, figure=BASE_FIGURES[chart], responsive=True,
                        config={"displaylogo":False, "scrollZoom":False, "modeBarButtonsToRemove":["toImage"]}, className="chart-graph"),
                        dcc.Markdown(caption, className="chart-caption")], className="chart-card " + extra_class)


app.layout = html.Div([
    dcc.Store(id="workspace-state", data=initial_workspace()),
    dcc.Store(id="chart-render-key"),
    dcc.Store(id="investigation-list-key"),
    dcc.Store(id="saved-investigations", storage_type="local"),
    dcc.Store(id="dialog-state"),
    dcc.Interval(id="initialize-storage", interval=350, max_intervals=1),
    dcc.Download(id="export-download"),
    html.Header([html.H1("Explore Relationships in NASA RadLab Radiation Measurements"),
                 html.Nav([action("Dashboard", "navigate", "dashboard", **{"aria-current":"page"}), action("Investigations", "navigate", "investigations")], className="nav")], className="app-header"),
    # Keep one feedback source; route the visible message to the active workspace.
    html.Div(id="feedback", style={"display":"none"}),
    html.Div([
        html.Div([
            html.Div([
                chart_card("dose-time", "Compare absorbed radiation dose rates over time. Drag horizontally to select a time range, or click a measurement to inspect and annotate it.", "chart-time"),
                chart_card("ground-track", "Explore the geographic context of observations along the ISS orbit. Use box or lasso selection to find related readings."),
                chart_card("geomagnetic", "Explore magnetic field strength (B) and L-shell (L). Select clusters to examine their corresponding time, location and radiation readings.")
            ], className="chart-grid"),
            html.Aside([html.Div([html.H3("Event Details"), action("Reset selection", "reset")], className="details-header"),
                        html.Div(id="dashboard-feedback", className="feedback", role="status", **{"aria-live":"polite"}),
                        html.Div(id="selection-details", className="details-scroll"), html.Div(id="details-actions", className="details-footer")], className="details-panel")
        ], className="workspace"),
        html.Div([html.Span("INSTRUMENTS", className="muted"),
                  dcc.Checklist(id="instrument-filter", options=[{"label":html.Span([html.Span(className="legend-swatch", style={"backgroundColor":color}), name]),"value":name} for name,color in instrument_colors.items()], value=list(instrument_colors), inline=True, labelStyle={"marginRight":"12px"}),
                  html.Span([html.Span(className="legend-evidence"), "Investigation"]), html.Span([html.Span(className="legend-candidate"), "Candidate"]), html.Span([html.Span(className="legend-note"), "Annotation"])], className="legend")
    ], id="dashboard-view", className="desktop-view"),
    html.Div([html.Div([html.Div([html.H2("Saved Investigations"), html.P("Investigations are stored in this browser. Export a ZIP to retain a portable copy.", className="muted")]),
                       action("Restore examples", "restore-examples", title="Recreate missing examples without changing existing investigations")], className="investigations-header"),
              html.Div(id="investigations-feedback", className="feedback", role="status", **{"aria-live":"polite"}),
              html.Div(id="investigation-list", className="investigations-list")], id="investigations-view", style={"display":"none"}),
    # Keep editor inputs mounted so the interaction callback always has their values.
    html.Div(html.Div([html.H3(id="dialog-title"), html.Div(id="dialog-message", className="muted"), html.Div(id="dialog-error", role="alert", style={"color":"#E6F676"}),
                       html.Div([html.Label("Investigation name", htmlFor="editor-name"), dcc.Input(id="editor-name", type="text", maxLength=160, placeholder="Give this investigation a name")], id="name-field"),
                       html.Div([html.Label("Description or annotation", htmlFor="editor-note"), dcc.Textarea(id="editor-note", maxLength=4000, placeholder="What makes these observations interesting?")], id="note-field"),
                       html.Div([html.Label("Timestamp (UTC, ISO format)", htmlFor="editor-time"), dcc.Input(id="editor-time", type="text", placeholder="2019-12-24T15:30:00Z")], id="time-field"),
                       html.Div([action("Cancel", "dialog-cancel"), action("Confirm", "dialog-confirm", primary=True)], className="actions")], className="dialog", role="dialog", **{"aria-modal":"true","aria-labelledby":"dialog-title"}),
             id="dialog-backdrop", className="dialog-backdrop", style={"display":"none"})
], className="app-shell")

# --------------------------- EVENT DETAILS COMPONENTS ---------------------------
def stat(label, value):
    return html.Div([html.Div(label, className="muted"), html.Div(value, className="value")], className="stat-card")


def stats_grid(children):
    return html.Div(children, className="stat-grid")


def build_instrument_stats(rows):
    # Report sampled dose rates separately rather than combining instruments.
    result = []
    # Match the instrument order in the shared legend.
    for instrument in instrument_colors:
        readings = rows[rows.instrument == instrument]
        if readings.empty:
            continue
        rates = readings.absorbed_dose_rate
        result.extend([html.H4(f"{instrument} ({len(readings):,} readings)", style={"color":instrument_colors[instrument]}),
                       stats_grid([stat("Mean",f"{rates.mean():.2f} μGy/h"),stat("Median",f"{rates.median():.2f} μGy/h"),stat("Min",f"{rates.min():.2f} μGy/h"),stat("Max",f"{rates.max():.2f} μGy/h")])])
    return result


def summary_stats(rows):
    if rows.empty:
        return [html.P("No included measurements are visible under the current instrument filter.", className="muted")]
    start, end = rows.Date.min(), rows.Date.max()
    return [stats_grid([stat("Measurements", f"{len(rows):,}"), stat("Time coverage", f"{(end-start).total_seconds()/60:.1f} min"),
                        stat("First (UTC)",start.strftime("%H:%M:%S")),stat("Last (UTC)",end.strftime("%H:%M:%S")),
                        stat("B range", f"{rows.b.min():,.0f}–{rows.b.max():,.0f} nT"),stat("L range",f"{rows.l.min():.2f}–{rows.l.max():.2f}")]),
            *build_instrument_stats(rows)]


def window_rows(collection, scope, instruments):
    result = []
    previous = None
    for index, window in enumerate(collection["windows"], 1):
        start, end = pd.Timestamp(window["start"]), pd.Timestamp(window["end"])
        ids = window["ids"]
        rows = rows_for(visible_ids(ids,instruments))
        label = f"Window {index} · {start.strftime('%H:%M:%S')}–{end.strftime('%H:%M:%S')} UTC"
        caption = f"{len(rows)} visible / {len(ids)} readings · {(end-start).total_seconds()/60:.1f} min span"
        if previous is not None:
            caption += f" · +{(start-previous).total_seconds()/60:.1f} min since previous start"
        previous = start
        extra = " evidence" if scope=="working" else ""
        extra += " excluded" if not window["included"] else ""
        checkbox = action("☑" if window["included"] else "☐", "toggle-window", scope+":"+window["id"], role="checkbox", **{"aria-checked":str(window["included"]).lower(),"aria-label":("Exclude " if window["included"] else "Include ")+label})
        details = html.Details([html.Summary([html.Strong(label),html.Div(caption,className="muted")]),
                                *summary_stats(rows),html.Div([action("Annotate window", "annotate-window", scope+":"+window["id"],disabled=not window["included"]), action("Annotate time", "annotate-time", scope+":"+window["id"],disabled=not window["included"])],className="actions")])
        result.append(html.Div(html.Div([checkbox,details],className="window-head"),className="window-card"+extra))
    return result


def note_cards(collection, scope):
    result=[]
    ids=included_ids(collection)
    for n in collection.get("annotations", []):
        active=annotation_relevant(n,ids,collection["windows"])
        result.append(html.Div([html.Div(f"{n['anchor_type'].title()} · {chart_names.get(n['source_chart'],n['source_chart'])}" + (" · Excluded" if not active else ""),className="muted"),
                                html.Div(n["note"]),html.Div([action("Edit", "edit-note", scope+":"+n["id"]),action("Delete", "delete-note", scope+":"+n["id"])],className="actions")],className="note-card" + (" excluded" if not active else "")))
    return result


def collection_details(collection, scope, instruments):
    total=included_ids(collection)
    visible=visible_ids(total,instruments)
    windows=[w for w in collection["windows"] if w["included"]]
    parts=[html.Div(f"{len(visible):,} visible / {len(total):,} included measurements · {len(windows)} of {len(collection['windows'])} windows",className="muted")]
    if len(windows)>1:
        spacings=[(pd.Timestamp(b["start"])-pd.Timestamp(a["start"])).total_seconds()/60 for a,b in zip(windows,windows[1:])]
        parts.append(stat("Median included window-start spacing",f"{pd.Series(spacings).median():.1f} min"))
    parts.extend(window_rows(collection,scope,instruments))
    if total:
        parts.append(html.Div([action("Annotate entire selection", "annotate-selection",scope)],className="actions"))
    parts.extend([html.H4(f"Annotations ({len(collection.get('annotations',[]))})"), *note_cards(collection,scope)])
    if not collection.get("annotations"):
        parts.append(html.Div("No annotations yet.",className="muted"))
    parts.extend([html.H4("Included observation statistics"),*summary_stats(rows_for(visible))])
    return parts


def build_event_details(workspace, saved, instruments):
    working,candidate=workspace.get("working"),workspace["candidate"]
    parts=[]
    if working:
        parts.extend([html.Div([html.Strong(working["name"]),html.Div("Unsaved changes" if dirty(workspace,saved) else "Open investigation",className="muted"),html.P(working.get("description", ""))],className="notice")])
    if workspace.get("point"):
        point=workspace["point"]
        if point.get("id") in valid_ids:
            row=record_index.loc[point["id"]]
            parts.append(html.Div([html.Strong("Pinned measurement"),html.Div(f"{row.instrument} · {row.Date.strftime('%H:%M:%S UTC')}",className="muted"),
                                   html.Div(f"{row.absorbed_dose_rate:.2f} μGy/h · B {row.b:,.0f} nT · L {row.l:.3f}"),
                                   html.Div([action("Annotate point", "annotate-point"),action("Clear point", "clear-point")],className="actions")],className="point-card"))
    if candidate["windows"]:
        parts.extend([html.Hr(className="section-line"),html.H4("Candidate selection"),*collection_details(candidate,"candidate",instruments)])
        if working:
            parts.append(html.Div([action("Add to Investigation", "add-candidate",primary=True,disabled=not included_ids(candidate)),action("Discard selection", "reset", "candidate")],className="actions"))
    if working:
        parts.extend([html.Hr(className="section-line"),html.H4("Investigation evidence"),*collection_details(working,"working",instruments)])
    elif not candidate["windows"]:
        parts.extend([html.H4("Full dataset"),html.Div("Select observations in any chart to investigate a subset.",className="muted"),
                      *summary_stats(df[df.instrument.isin(instruments)])])
    parts.append(html.P("Windows use gaps between selected readings, not verified orbital boundaries. Means are sampled dose rates, not time-weighted or accumulated dose.",className="muted"))
    return parts


def build_footer(workspace,saved):
    working=workspace.get("working")
    if working:
        return [action("Save Changes", "save-changes",primary=True,disabled=not dirty(workspace,saved) or not included_ids(working)),
                action("Save as New", "save-as",disabled=not included_ids(working)),action("Revert", "revert",disabled=not dirty(workspace,saved)),
                action("Export", "export-active",working["id"]),action("Close", "close")]
    return [action("Save Investigation", "save-new",primary=True,disabled=not included_ids(workspace["candidate"]))]


def build_investigation_list(saved):
    if not saved:
        return [html.P("No saved investigations. Explore the Dashboard and save a selection.",className="muted")]
    cards=[]
    for item in saved:
        key=item["id"]
        ok=compatible(item)
        ids=included_ids(item) if ok else []
        windows=item.get("windows",[])
        time_label=(f"{pd.Timestamp(windows[0]['start']).strftime('%H:%M:%S')}–{pd.Timestamp(windows[-1]['end']).strftime('%H:%M:%S')} UTC" if windows else "No time coverage")
        cards.append(html.Article([html.H3(item["name"]),html.Div("Example investigation" if item.get("example") else "Saved investigation",className="muted"),
                                  html.P(item.get("description") or "No description."),html.Div(f"{len(ids):,} measurements · {len(windows)} {'window' if len(windows)==1 else 'windows'} · {len(item.get('annotations',[]))} {'annotation' if len(item.get('annotations',[]))==1 else 'annotations'}",className="muted"),
                                  html.Div(time_label,className="muted"),html.Div("Modified: "+item.get("modified_at","")[:10],className="muted"),
                                  html.Div("Dataset or schema changed. Reopening and export are disabled." if not ok else "",className="muted"),
                                  html.Div([action("Open in Dashboard", "open",key,primary=True,disabled=not ok),action("Edit", "rename",key),action("Export", "export",key,disabled=not ok),action("Delete", "delete",key)],className="investigation-actions")],className="investigation-card"))
    return cards

# --------------------------- EXPORT INVESTIGATIONS ---------------------------
def export_package(item):
    ids=included_ids(item)
    rows=rows_for(ids)[original_columns+["record_id"]].copy()
    window_map={i:f"W{j:03d}" for j,w in enumerate(item["windows"],1) for i in w["ids"] if w["included"]}
    rows["investigation_id"]=item["id"]
    rows["investigation_name"]=item["name"]
    rows["time_window_id"]=rows.record_id.map(window_map)
    columns=["annotation_id","investigation_id","note","source_chart","anchor_type","anchor_reference","record_ids","created_at","modified_at"]
    annotation_rows=[]
    for n in active_notes(item):
        annotation_rows.append({"annotation_id":n["id"],"investigation_id":item["id"],"note":n["note"],"source_chart":chart_names.get(n["source_chart"],n["source_chart"]),
                                "anchor_type":n["anchor_type"],"anchor_reference":json.dumps(n["anchor_reference"],ensure_ascii=False),
                                "record_ids":json.dumps(sorted(set(n["record_ids"]) & set(ids))),"created_at":n["created_at"],"modified_at":n["modified_at"]})
    buffer=io.BytesIO()
    with zipfile.ZipFile(buffer,"w",zipfile.ZIP_DEFLATED) as archive:
        archive.writestr("measurements.csv",rows.to_csv(index=False))
        archive.writestr("annotations.csv",pd.DataFrame(annotation_rows,columns=columns).to_csv(index=False))
    return buffer.getvalue()

# --------------------------- INTERACTION STATE AND DIALOGS ---------------------------
def dialog(kind,title,message="",**extra):
    return {"kind":kind,"title":title,"message":message,"token":new_id(),**extra}


def collection_for(workspace,scope):
    return workspace.get("working") if scope=="working" else workspace["candidate"]


def store_item(saved,item):
    # Replace by ID, never by the user-visible name.
    return [item if old["id"]==item["id"] else old for old in saved] if lookup(saved,item["id"]) else [item]+saved


def open_item(workspace,item):
    workspace.update(page="dashboard",working=copy.deepcopy(item),candidate=empty_candidate(),point=None,selection_epoch=new_id())


def clear_workspace(workspace):
    workspace.update(working=None,candidate=empty_candidate(),point=None,page="dashboard",selection_epoch=new_id())


def has_draft(workspace,saved):
    return dirty(workspace,saved) or bool(workspace["candidate"].get("annotations"))


def selection_from_event(payload,source,instruments):
    if not payload or not payload.get("points"):
        return None
    ids=clean_ids([i for p in payload["points"] if (i:=get_record_id(p.get("customdata"))) is not None])
    ids=visible_ids(ids,instruments)
    if not ids:
        return None
    # Preserve selection geometry when Plotly supplies it.
    geometry={k:payload[k] for k in ("range","lassoPoints") if k in payload}
    return make_candidate(ids,source,geometry)


# One callback owns all changes to candidate, working, and persistent investigation state.
@app.callback(Output("workspace-state","data"),Output("saved-investigations","data"),Output("dialog-state","data"),Output("feedback","children"),Output("export-download","data"),
              Input("initialize-storage","n_intervals"),
              Input("dose-time","selectedData"),Input("ground-track","selectedData"),Input("geomagnetic","selectedData"),
              Input("dose-time","clickData"),Input("ground-track","clickData"),Input("geomagnetic","clickData"),
              Input({"type":"action","action":ALL,"key":ALL},"n_clicks"),
              State({"type":"action","action":ALL,"key":ALL},"id"),State("workspace-state","data"),State("saved-investigations","data"),State("dialog-state","data"),
              State("instrument-filter","value"),State("editor-name","value"),State("editor-note","value"),State("editor-time","value"),prevent_initial_call=True)
def capture_selection(init,time_selection,ground_selection,magnetic_selection,time_click,ground_click,magnetic_click,clicks,button_ids,workspace,saved,editor,instruments,name_text,note_text,time_text):
    source=ctx.triggered_id
    triggered=ctx.triggered[0]["prop_id"] if ctx.triggered else ""
    w=copy.deepcopy(workspace or initial_workspace())
    # None is uninitialized storage; an empty list is an intentional deletion of all examples.
    new_saved=seed_investigations() if saved is None else copy.deepcopy(saved)
    saved_output=new_saved if saved is None else no_update
    unchanged=(no_update,saved_output,no_update,no_update,no_update)
    if source=="initialize-storage":
        return unchanged
    if source in chart_ids:
        if w["page"]!="dashboard" or editor:
            return unchanged
        if triggered.endswith(".selectedData"):
            payload=dict(zip(chart_ids,[time_selection,ground_selection,magnetic_selection]))[source]
            candidate=selection_from_event(payload,source,instruments or [])
            if not candidate:
                return unchanged
            # Repeating a brush should not leave behind native selection styling.
            if all_ids(candidate)==all_ids(w["candidate"]):
                return unchanged
            if w["candidate"]["annotations"]:
                return no_update,saved_output,dialog("confirm-replace","Replace candidate selection?","Unsaved candidate annotations will be discarded.",candidate=candidate),"",no_update
            w["candidate"]=candidate
            w["point"]=None
            w["selection_epoch"]=new_id()
            return w,saved_output,no_update,"Candidate selection updated.",no_update
        if triggered.endswith(".clickData"):
            payload=dict(zip(chart_ids,[time_click,ground_click,magnetic_click]))[source]
            if not payload or not payload.get("points"):
                return unchanged
            record_id=get_record_id(payload["points"][0].get("customdata"))
            if record_id is None:
                return unchanged
            w["point"]={"id":record_id,"source":source}
            return w,saved_output,no_update,"Measurement pinned in Event Details.",no_update
        return unchanged
    if not isinstance(source,dict) or source.get("type")!="action":
        return unchanged
    # Dynamic controls report zero clicks when first rendered; ignore those events.
    count=next((v for v,i in zip(clicks or [],button_ids or []) if i==source),0)
    if not count:
        return unchanged
    command,key=source["action"],source["key"]
    candidate,working=w["candidate"],w.get("working")
    if editor and command not in ("dialog-confirm","dialog-cancel"):
        return unchanged
    if command=="navigate":
        w["page"]=key
        return w,saved_output,no_update,"",no_update
    if command=="reset":
        if candidate["annotations"]:
            return no_update,saved_output,dialog("confirm-reset","Discard candidate selection?","Unsaved candidate annotations will be discarded."),"",no_update
        w["candidate"]=empty_candidate();w["point"]=None;w["selection_epoch"]=new_id()
        return w,saved_output,no_update,"Candidate selection cleared.",no_update
    if command=="clear-point":
        w["point"]=None
        return w,saved_output,no_update,"",no_update
    if command=="toggle-window":
        scope,window_id=key.split(":",1)
        collection=collection_for(w,scope)
        if collection:
            for window in collection["windows"]:
                if window["id"]==window_id:
                    window["included"]=not window["included"]
                    break
        return w,saved_output,no_update,"Included evidence updated.",no_update
    if command=="add-candidate" and working and included_ids(candidate):
        if len(active_notes(candidate))<len(candidate["annotations"]):
            return no_update,saved_output,dialog("confirm-add","Add included candidate evidence?","Annotations tied only to excluded candidate evidence will not be incorporated."),"",no_update
        merge_candidate(working,candidate);w["candidate"]=empty_candidate();w["point"]=None
        return w,saved_output,no_update,"Candidate evidence added. Save Changes to preserve it.",no_update
    if command in ("save-new","save-as"):
        collection=candidate if command=="save-new" else working
        if not included_ids(collection):
            return unchanged
        return no_update,saved_output,dialog(command,"Save Investigation" if command=="save-new" else "Save as New Investigation", "Only included evidence and applicable annotations will be saved." + (" The unincorporated candidate selection will be cleared." if command=="save-as" and candidate["windows"] else ""),name=(working["name"]+" (copy)") if command=="save-as" else "",note=working.get("description","") if command=="save-as" else ""),"",no_update
    if command=="save-changes" and working and included_ids(working):
        if len(active_notes(working))<len(working["annotations"]):
            return no_update,saved_output,dialog("confirm-save","Save changes?","Annotations tied only to excluded evidence will be removed from the saved version."),"",no_update
        item=snapshot(working);new_saved=store_item(new_saved,item);w["working"]=copy.deepcopy(item)
        return w,new_saved,no_update,"Investigation saved.",no_update
    if command in ("open","close","revert"):
        if command=="open":
            item=lookup(new_saved,key)
            if not item or not compatible(item): return unchanged
        if has_draft(w,new_saved):
            return no_update,saved_output,dialog("confirm-transition","Discard unsaved changes?","Your last saved investigation will remain unchanged.",command=command,key=key),"",no_update
        if command=="open": open_item(w,item)
        elif command=="close": clear_workspace(w)
        elif working and (item:=lookup(new_saved,working["id"])): open_item(w,item)
        return w,saved_output,no_update,"",no_update
    if command=="restore-examples":
        # Restore only missing example IDs; preserve all existing research work.
        missing=[item for item in seed_investigations() if not lookup(new_saved,item["id"])]
        if not missing:
            return no_update,saved_output,no_update,"All three examples are already available.",no_update
        return no_update,new_saved+missing,no_update,f"Restored {len(missing)} example investigation{'s' if len(missing)!=1 else ''}.",no_update
    if command=="rename":
        item=lookup(new_saved,key)
        if item:
            return no_update,saved_output,dialog("rename","Edit investigation details",name=item["name"],note=item.get("description",""),key=key),"",no_update
    if command=="delete":
        item=lookup(new_saved,key)
        if item:
            return no_update,saved_output,dialog("confirm-delete","Delete investigation?",f"Delete {item['name']} and its saved annotations? This cannot be undone.",key=key),"",no_update
    if command in ("export", "export-active"):
        item=lookup(new_saved,key)
        if item and compatible(item):
            import re
            filename=re.sub(r"[^A-Za-z0-9_-]+","_",item["name"]).strip("_") or "investigation"
            msg="Exported last saved version. Unsaved changes were not included." if working and key==working["id"] and dirty(w,new_saved) else "Investigation exported."
            return no_update,saved_output,no_update,msg,dcc.send_bytes(export_package(item),filename+".zip")
    if command.startswith("annotate-") or command=="edit-note":
        # All annotation entry points use the same editor and anchor model.
        if command=="annotate-point":
            point=w.get("point")
            if not point: return unchanged
            rid=point["id"]
            scope="working" if rid in included_ids(working) else "candidate"
            target={"scope":scope,"source":point["source"],"anchor_type":"point","anchor":note_record_anchor(rid),"ids":[rid],"add_point":rid not in included_ids(candidate) and scope=="candidate"}
        elif command=="edit-note":
            scope,nid=key.split(":",1);collection=collection_for(w,scope)
            n=next((n for n in (collection or {}).get("annotations",[]) if n["id"]==nid),None)
            if not n: return unchanged
            target={"scope":scope,"source":n["source_chart"],"anchor_type":n["anchor_type"],"anchor":n["anchor_reference"],"ids":n["record_ids"],"existing":n,"note":n["note"]}
        else:
            scope,_,wid=key.partition(":");collection=collection_for(w,scope)
            if not collection or not included_ids(collection): return unchanged
            ids=included_ids(collection);chart=collection.get("source") or "dose-time";anchor={"record_ids":ids};kind="range"
            if command=="annotate-window":
                window=next((a for a in collection["windows"] if a["id"]==wid and a["included"]),None)
                if not window: return unchanged
                ids=window["ids"];chart="dose-time";anchor={"start":window["start"],"end":window["end"]}
            elif command=="annotate-time":
                window=next((a for a in collection["windows"] if a["id"]==wid and a["included"]),None)
                if not window: return unchanged
                kind="time";chart="dose-time";ids=[];anchor={"time":window["start"]}
            else:
                if collection.get("geometry"): anchor["geometry"]=collection["geometry"]
            target={"scope":scope,"source":chart,"anchor_type":kind,"anchor":anchor,"ids":ids}
            if command=="annotate-time": target["window_bounds"]=[window["start"],window["end"]]
        return no_update,saved_output,dialog("annotation","Edit annotation" if target.get("existing") else "Add annotation",f"{target['anchor_type'].title()} · {chart_names.get(target['source'],target['source'])}",**target),"",no_update
    if command=="delete-note":
        scope,nid=key.split(":",1)
        return no_update,saved_output,dialog("confirm-note-delete","Delete annotation?","The scientific measurements will not change.",scope=scope,nid=nid),"",no_update
    if command=="dialog-cancel":
        return no_update,saved_output,None,"",no_update
    if command!="dialog-confirm" or not editor:
        return unchanged
    kind=editor["kind"]
    if kind in ("save-new","save-as","rename"):
        title=(name_text or "").strip();description=(note_text or "").strip()
        if not title:
            return no_update,saved_output,no_update,"Enter an investigation name.",no_update
        if kind=="rename":
            item=lookup(new_saved,editor["key"])
            if not item: return no_update,saved_output,None,"Investigation not found.",no_update
            item.update(name=title,description=description,modified_at=now_utc())
            if working and working["id"]==item["id"]: working.update(name=title,description=description)
            return w,new_saved,None,"Investigation details updated.",no_update
        collection=candidate if kind=="save-new" else working
        if not included_ids(collection): return no_update,saved_output,None,"No included observations.",no_update
        item=snapshot(collection,title,description,new_id());item["created_at"]=now_utc();item["example"]=False
        if kind=="save-new": item["selection_sources"]=[{"chart":candidate.get("source"),"geometry":candidate.get("geometry",{}),"record_ids":included_ids(candidate)}]
        new_saved=store_item(new_saved,item);open_item(w,item)
        return w,new_saved,None,"Investigation saved.",no_update
    if kind=="annotation":
        text=(note_text or "").strip()
        if not text: return no_update,saved_output,no_update,"Enter an annotation note.",no_update
        scope=editor["scope"];collection=collection_for(w,scope);anchor=copy.deepcopy(editor["anchor"]);ids=editor["ids"]
        if not collection: return no_update,saved_output,None,"No active selection.",no_update
        if editor["anchor_type"]=="time":
            try:
                timestamp=pd.Timestamp(time_text)
                timestamp=timestamp.tz_localize("UTC") if timestamp.tzinfo is None else timestamp.tz_convert("UTC")
                if pd.isna(timestamp): raise ValueError("Missing timestamp")
                anchor={"time":timestamp.isoformat()}
                if not any(pd.Timestamp(a["start"])<=timestamp<=pd.Timestamp(a["end"]) for a in collection["windows"] if a["included"]): raise ValueError("Outside included windows")
                if editor.get("window_bounds") and not pd.Timestamp(editor["window_bounds"][0])<=timestamp<=pd.Timestamp(editor["window_bounds"][1]): raise ValueError("Outside selected window")
            except (ValueError,TypeError,OverflowError): return no_update,saved_output,no_update,"Enter a valid UTC timestamp inside the selected time window.",no_update
        if editor.get("add_point"):
            # Adding an explicitly annotated point must not discard other candidates.
            prior_notes=collection["annotations"]
            included=set(included_ids(collection))|set(ids)
            excluded=set(all_ids(collection))-included
            collection["windows"]=make_windows(list(included))+[dict(a,included=False) for a in make_windows(list(excluded))]
            collection["windows"].sort(key=lambda a:(a["start"],not a["included"],a["id"]))
            collection["source"]=collection.get("source") or editor["source"]
            collection["annotations"]=prior_notes
        n=make_note(text,editor["source"],editor["anchor_type"],anchor,ids,editor.get("existing"))
        collection["annotations"]=[a for a in collection["annotations"] if a["id"]!=n["id"]]+[n]
        return w,saved_output,None,"Annotation added to working evidence." if scope=="working" else "Annotation added to candidate selection.",no_update
    if kind=="confirm-replace": w["candidate"]=editor["candidate"];w["point"]=None;w["selection_epoch"]=new_id()
    elif kind=="confirm-reset": w["candidate"]=empty_candidate();w["point"]=None;w["selection_epoch"]=new_id()
    elif kind=="confirm-add" and working: merge_candidate(working,candidate);w["candidate"]=empty_candidate();w["point"]=None
    elif kind=="confirm-save" and working:
        item=snapshot(working);new_saved=store_item(new_saved,item);w["working"]=copy.deepcopy(item);saved_output=new_saved
    elif kind=="confirm-transition":
        if editor["command"]=="close": clear_workspace(w)
        else:
            item=lookup(new_saved,editor["key"] if editor["command"]=="open" else working["id"] if working else "")
            if item and compatible(item): open_item(w,item)
    elif kind=="confirm-delete":
        new_saved=[a for a in new_saved if a["id"]!=editor["key"]];saved_output=new_saved
        if working and working["id"]==editor["key"]: clear_workspace(w);w["page"]="investigations"
    elif kind=="confirm-note-delete":
        collection=collection_for(w,editor["scope"])
        if collection: collection["annotations"]=[n for n in collection["annotations"] if n["id"]!=editor["nid"]]
    return w,saved_output,None,"Changes applied.",no_update

# --------------------------- RENDER FROM SHARED STATE ---------------------------
# Only evidence, annotations and instrument visibility affect the scientific figures.
def chart_render_key(workspace, instruments):
    candidate, working = workspace["candidate"], workspace.get("working")
    state = [included_ids(candidate), included_ids(working), active_notes(candidate), active_notes(working), instruments, workspace.get("selection_epoch", "initial")]
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


# Skip expensive figure redraws when only a point is pinned or navigation changes.
@app.callback(Output("dose-time","figure"),Output("ground-track","figure"),Output("geomagnetic","figure"),
              Output("chart-render-key","data"),Input("workspace-state","data"),Input("instrument-filter","value"),
              State("chart-render-key","data"))
def update_coordinated_views(workspace,instruments,last_key):
    workspace=workspace or initial_workspace();instruments=instruments or []
    key=chart_render_key(workspace,instruments)
    if isinstance(last_key,dict) and key==last_key.get("key"):
        return no_update,no_update,no_update,no_update
    figures=[render_figure(chart,workspace,instruments) for chart in chart_ids]
    counts=[len(fig.data) for fig in figures]
    state={"key":key,"counts":counts}
    # Send complete figures once; subsequent responses leave static traces in the browser.
    if not isinstance(last_key,dict) or len(last_key.get("counts",[]))!=len(chart_ids):
        return (*figures,state)
    patches=[]
    for chart,fig,old_count in zip(chart_ids,figures,last_key["counts"]):
        base_count=len(BASE_FIGURES[chart].data)
        patch=Patch()
        for i in range(base_count):
            patch["data"][i]["visible"]=fig.data[i].visible
            patch["data"][i]["opacity"]=fig.data[i].opacity
            # Explicitly clear native selection and preserve the original instrument opacity.
            if fig.data[i].type in ("scatter", "scattergl", "scattergeo"):
                patch["data"][i]["selectedpoints"]=None
                patch["data"][i]["selected"]=fig.data[i].selected.to_plotly_json()
                patch["data"][i]["unselected"]=fig.data[i].unselected.to_plotly_json()
        # Replace only the temporary overlay traces and layout; keep original measurement arrays.
        for i in range(old_count-1,base_count-1,-1):
            del patch["data"][i]
        for trace in fig.data[base_count:]:
            patch["data"].append(trace.to_plotly_json())
        patch["layout"]=fig.layout.to_plotly_json()
        patches.append(patch)
    return (*patches,state)


# Render the details independently so they do not wait for full figure generation.
@app.callback(Output("selection-details","children"),Output("details-actions","children"),
              Input("workspace-state","data"),Input("saved-investigations","data"),Input("instrument-filter","value"))
def update_details(workspace,saved,instruments):
    workspace=workspace or initial_workspace();saved=saved or [];instruments=instruments or []
    return build_event_details(workspace,saved,instruments),build_footer(workspace,saved)


# Rebuild the saved collection only when persistent storage changes.
@app.callback(Output("investigation-list","children"),Output("investigation-list-key","data"),
              Input("saved-investigations","modified_timestamp"),Input("saved-investigations","data"),
              Input("workspace-state","data"),State("investigation-list-key","data"))
def update_investigation_list(timestamp,saved,workspace,last_key):
    # Refresh from persistent data and on navigation; skip unchanged lists.
    key=hashlib.sha256(json.dumps(saved or [],sort_keys=True).encode()).hexdigest()
    if key==last_key:
        return no_update,no_update
    return build_investigation_list(saved or []),key


# View changes need no scientific redraw.
@app.callback(Output("dashboard-view","style"),Output("investigations-view","style"),
              Output("dashboard-feedback","children"),Output("investigations-feedback","children"),
              Input("workspace-state","data"),Input("feedback","children"))
def update_page_visibility(workspace,feedback):
    dashboard=(workspace or initial_workspace())["page"]=="dashboard"
    message=feedback or ""
    return ({} if dashboard else {"display":"none"}, {"display":"none"} if dashboard else {},
            message if dashboard else "", "" if dashboard else message)

# The editor renders separately so updating a chart cannot overwrite typed notes.
@app.callback(Output("dialog-backdrop","style"),Output("dialog-title","children"),Output("dialog-message","children"),
              Output("name-field","style"),Output("note-field","style"),Output("time-field","style"),
              Output("editor-name","value"),Output("editor-note","value"),Output("editor-time","value"),Input("dialog-state","data"))
def render_dialog(editor):
    hidden={"display":"none"}
    if not editor: return hidden,"","",hidden,hidden,hidden,"","",""
    named=editor["kind"] in ("save-new","save-as","rename")
    note=named or editor["kind"]=="annotation"
    timed=editor["kind"]=="annotation" and editor.get("anchor_type")=="time"
    return {},editor["title"],editor.get("message",""),{} if named else hidden,{} if note else hidden,{} if timed else hidden,editor.get("name",""),editor.get("note",""),editor.get("anchor",{}).get("time","")

# Keep validation feedback visible while the modal editor is open.
@app.callback(Output("dialog-error","children"),Input("feedback","children"),Input("dialog-state","data"))
def show_dialog_feedback(message,editor):
    return message if editor and message and message.startswith("Enter ") else ""

# Keep navigation state visible without unmounting either workspace.
@app.callback(Output({"type":"action","action":"navigate","key":"dashboard"},"className"),
              Output({"type":"action","action":"navigate","key":"investigations"},"className"),
              Output({"type":"action","action":"navigate","key":"dashboard"},"aria-current"),
              Output({"type":"action","action":"navigate","key":"investigations"},"aria-current"),
              Input("workspace-state","data"))
def highlight_navigation(workspace):
    dashboard=(workspace or initial_workspace())["page"]=="dashboard"
    return "active" if dashboard else "", "" if dashboard else "active", "page" if dashboard else "false", "false" if dashboard else "page"



# Run locally; Render uses Gunicorn and the server above.
if __name__ == "__main__":
    import os
    app.run(host="0.0.0.0", port=int(os.environ.get("PORT", 8050)), debug=False)
