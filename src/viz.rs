use crate::model::{LibraryStats, RecallCard, Vault};

fn escape_html(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
    for ch in input.chars() {
        match ch {
            '&' => out.push_str("&amp;"),
            '<' => out.push_str("&lt;"),
            '>' => out.push_str("&gt;"),
            '"' => out.push_str("&quot;"),
            '\'' => out.push_str("&#39;"),
            _ => out.push(ch),
        }
    }
    out
}

fn safe_json<T: serde::Serialize>(value: &T) -> String {
    serde_json::to_string(value)
        .unwrap_or_else(|_| "null".to_string())
        .replace("</", "<\\/")
        .replace('\u{2028}', "\\u2028")
        .replace('\u{2029}', "\\u2029")
}

/// Render a self-contained, zero-CDN interactive Brain & Vault Explorer HTML document.
pub fn render_brain_html(
    vaults: &[Vault],
    encounters: &[RecallCard],
    synapses: &[(String, String, f64)],
    stats: &LibraryStats,
) -> String {
    let vaults_json = safe_json(&vaults);
    let encounters_json = safe_json(&encounters);
    let synapses_json = safe_json(&synapses);
    let stats_json = safe_json(&stats);

    let title_text = escape_html("Memory-Arch — Brain & Vault Explorer");
    let cost_display = escape_html(&format!("${:.5}", stats.jev_estimated_cost_usd));
    let tokens_display = escape_html(&format!("{} tok", stats.jev_input_tokens));
    let vaults_shelves_display = escape_html(&format!("{} / {}", stats.vaults, stats.shelves));

    format!(
        r####"<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{title_text}</title>
<style>
  :root {{
    --bg: #090b10;
    --bg-elev: #0f131b;
    --bg-card: #131924;
    --bg-card-hover: #192130;
    --border: #1e2636;
    --border-strong: #2d3950;
    --text: #e6ebf5;
    --text-dim: #96a3b8;
    --text-muted: #64728a;
    --accent-core: #f5b841;
    --accent-standard: #38bdf8;
    --accent-passing: #94a3b8;
    --accent-noise: #526075;
    --accent-active: #34d399;
    --accent-superseded: #f87171;
    --accent-synapse: #818cf8;
    --persp-user: #60a5fa;
    --persp-agent: #2dd4bf;
    --persp-thought: #a78bfa;
    --persp-opinion: #fb923c;
    --persp-bond: #fb7185;
    --serif: Georgia, "Times New Roman", serif;
    --sans: ui-sans-serif, -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, sans-serif;
    --mono: ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace;
  }}

  * {{ box-sizing: border-box; margin: 0; padding: 0; }}

  html, body {{
    height: 100%;
    background: var(--bg);
    color: var(--text);
    font-family: var(--sans);
    font-size: 13px;
    line-height: 1.5;
    -webkit-font-smoothing: antialiased;
  }}

  body {{
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}

  /* Top Telemetry HUD */
  .hud {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 12px 20px;
    padding: 12px 20px;
    background: linear-gradient(180deg, #0e131d 0%, #0a0d14 100%);
    border-bottom: 1px solid var(--border);
    flex-shrink: 0;
  }}

  .brand {{
    display: flex;
    align-items: baseline;
    gap: 12px;
  }}

  .brand-kicker {{
    font-family: var(--mono);
    font-size: 10px;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--accent-core);
    border: 1px solid rgba(245, 184, 65, 0.35);
    padding: 2px 7px;
    border-radius: 3px;
  }}

  .brand-title {{
    font-family: var(--serif);
    font-size: 18px;
    font-weight: 600;
    letter-spacing: -0.01em;
    color: var(--text);
  }}

  .telemetry-grid {{
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
  }}

  .metric {{
    background: var(--bg-elev);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 5px 10px;
    min-width: 84px;
    display: flex;
    flex-direction: column;
    gap: 1px;
  }}

  .metric-label {{
    font-family: var(--mono);
    font-size: 9px;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: var(--text-muted);
  }}

  .metric-val {{
    font-family: var(--mono);
    font-size: 13px;
    font-weight: 600;
    color: var(--text);
  }}

  .metric-val.core {{ color: var(--accent-core); }}
  .metric-val.active {{ color: var(--accent-active); }}
  .metric-val.std {{ color: var(--accent-standard); }}
  .metric-val.muted {{ color: var(--text-dim); }}

  .emergent-trigger {{
    font-family: var(--mono);
    font-size: 11px;
    font-weight: 600;
    color: #e9d5ff;
    background: linear-gradient(135deg, rgba(167, 139, 250, 0.16), rgba(251, 113, 133, 0.14));
    border: 1px solid rgba(167, 139, 250, 0.45);
    border-radius: 6px;
    padding: 7px 12px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 7px;
    transition: border-color 0.15s, background 0.15s, transform 0.12s;
  }}
  .emergent-trigger:hover {{
    border-color: var(--persp-thought);
    background: linear-gradient(135deg, rgba(167, 139, 250, 0.24), rgba(251, 113, 133, 0.22));
  }}
  .emergent-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--persp-thought);
    box-shadow: 0 0 8px rgba(167, 139, 250, 0.8);
  }}

  /* Immediate Surface Live Recency Strip */
  .immediate-surface {{
    background: linear-gradient(180deg, #0d121c 0%, #0a0e16 100%);
    border-bottom: 1px solid var(--border);
    padding: 8px 20px 10px;
    flex-shrink: 0;
  }}
  .immediate-surface.collapsed .surface-strip {{
    display: none;
  }}
  .surface-header {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 10px;
    margin-bottom: 7px;
  }}
  .immediate-surface.collapsed .surface-header {{
    margin-bottom: 0;
  }}
  .surface-title-group {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}
  .pulse-dot {{
    width: 7px;
    height: 7px;
    border-radius: 50%;
    background: var(--accent-active);
    box-shadow: 0 0 8px rgba(52, 211, 153, 0.75);
  }}
  .surface-title {{
    font-family: var(--mono);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.13em;
    color: var(--accent-active);
    font-weight: 600;
  }}
  .surface-meta {{
    font-family: var(--mono);
    font-size: 10px;
    color: var(--text-muted);
  }}
  .surface-strip {{
    display: flex;
    gap: 8px;
    overflow-x: auto;
    padding-bottom: 2px;
  }}
  .surface-card {{
    flex: 0 0 245px;
    text-align: left;
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 10px;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    gap: 4px;
    color: var(--text);
    transition: border-color 0.15s, background 0.15s;
  }}
  .surface-card:hover {{
    border-color: var(--border-strong);
    background: var(--bg-card-hover);
  }}
  .surface-card.selected {{
    border-color: var(--accent-active);
    background: rgba(52, 211, 153, 0.08);
  }}
  .surface-card-top {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }}
  .surface-age {{
    font-family: var(--mono);
    font-size: 9px;
    color: var(--accent-active);
  }}
  .surface-card-text {{
    font-size: 11.5px;
    color: var(--text);
    line-height: 1.35;
    display: -webkit-box;
    -webkit-line-clamp: 2;
    -webkit-box-orient: vertical;
    overflow: hidden;
  }}
  .surface-card-foot {{
    font-family: var(--mono);
    font-size: 9px;
    color: var(--text-muted);
    display: flex;
    justify-content: space-between;
    gap: 6px;
  }}

  /* Workspace Grid */
  .workspace {{
    display: grid;
    grid-template-columns: 270px 1fr 440px;
    flex: 1;
    min-height: 0;
  }}

  @media (max-width: 1180px) {{
    body {{ overflow: auto; }}
    .workspace {{
      grid-template-columns: 250px 1fr;
      grid-template-rows: 420px auto;
    }}
    .inspector {{ grid-column: 1 / -1; border-left: none; border-top: 1px solid var(--border); }}
  }}

  @media (max-width: 760px) {{
    .workspace {{
      grid-template-columns: 1fr;
      grid-template-rows: auto 380px auto;
    }}
    .sidebar {{ border-right: none; border-bottom: 1px solid var(--border); max-height: 280px; }}
  }}

  /* Sidebar: Vaults & Shelves */
  .sidebar {{
    background: var(--bg-elev);
    border-right: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }}

  .pane-header {{
    padding: 12px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    flex-shrink: 0;
  }}

  .pane-title {{
    font-family: var(--mono);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.14em;
    color: var(--text-dim);
  }}

  .sidebar-scroll {{
    overflow-y: auto;
    padding: 10px;
    flex: 1;
  }}

  .all-btn {{
    width: 100%;
    text-align: left;
    background: var(--bg-card);
    border: 1px solid var(--border);
    color: var(--text);
    padding: 8px 10px;
    border-radius: 6px;
    cursor: pointer;
    display: flex;
    justify-content: space-between;
    align-items: center;
    margin-bottom: 12px;
    font-size: 12px;
    font-weight: 500;
    transition: border-color 0.15s, background 0.15s;
  }}

  .all-btn:hover {{ border-color: var(--border-strong); background: var(--bg-card-hover); }}
  .all-btn.selected {{ border-color: var(--accent-standard); background: rgba(56, 189, 248, 0.08); }}

  .vault-group {{
    margin-bottom: 12px;
  }}

  .vault-btn {{
    width: 100%;
    text-align: left;
    background: transparent;
    border: 1px solid transparent;
    color: var(--text);
    padding: 6px 8px;
    border-radius: 5px;
    cursor: pointer;
    display: flex;
    flex-direction: column;
    gap: 2px;
    transition: background 0.15s, border-color 0.15s;
  }}

  .vault-btn:hover {{ background: rgba(255, 255, 255, 0.03); }}
  .vault-btn.selected {{
    background: rgba(245, 184, 65, 0.08);
    border-color: rgba(245, 184, 65, 0.35);
  }}

  .vault-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }}

  .vault-name {{
    font-family: var(--serif);
    font-size: 14px;
    font-weight: 600;
    color: var(--text);
  }}

  .vault-slug {{
    font-family: var(--mono);
    font-size: 10px;
    color: var(--text-muted);
  }}

  .vault-desc {{
    font-size: 11px;
    color: var(--text-muted);
    line-height: 1.35;
  }}

  .shelf-list {{
    margin-top: 4px;
    padding-left: 10px;
    border-left: 1px solid var(--border);
    margin-left: 8px;
    display: flex;
    flex-direction: column;
    gap: 3px;
  }}

  .shelf-btn {{
    width: 100%;
    text-align: left;
    background: transparent;
    border: 1px solid transparent;
    color: var(--text-dim);
    padding: 5px 8px;
    border-radius: 5px;
    cursor: pointer;
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    font-size: 12px;
    transition: background 0.15s, border-color 0.15s, color 0.15s;
  }}

  .shelf-btn:hover {{
    background: var(--bg-card);
    color: var(--text);
  }}

  .shelf-btn.selected {{
    background: rgba(56, 189, 248, 0.12);
    border-color: rgba(56, 189, 248, 0.45);
    color: var(--text);
  }}

  .count-pill {{
    font-family: var(--mono);
    font-size: 10px;
    color: var(--text-dim);
    background: rgba(255, 255, 255, 0.05);
    padding: 1px 6px;
    border-radius: 999px;
    flex-shrink: 0;
  }}

  /* Center: Synaptic Graph */
  .graph-pane {{
    position: relative;
    background: radial-gradient(circle at 50% 45%, #121826 0%, #090b10 72%);
    display: flex;
    flex-direction: column;
    min-height: 0;
    overflow: hidden;
  }}

  .graph-toolbar {{
    display: flex;
    align-items: center;
    gap: 8px;
  }}

  .mini-btn {{
    font-family: var(--mono);
    font-size: 10px;
    background: var(--bg-card);
    color: var(--text-dim);
    border: 1px solid var(--border);
    border-radius: 4px;
    padding: 3px 8px;
    cursor: pointer;
    transition: border-color 0.15s, color 0.15s;
  }}

  .mini-btn:hover {{ border-color: var(--border-strong); color: var(--text); }}
  .mini-btn.active {{ border-color: var(--accent-synapse); color: var(--text); background: rgba(129, 140, 248, 0.15); }}

  .canvas-wrap {{
    position: relative;
    flex: 1;
    min-height: 0;
  }}

  #synapse-canvas {{
    width: 100%;
    height: 100%;
    display: block;
    cursor: grab;
  }}

  #synapse-canvas:active {{ cursor: grabbing; }}

  .graph-empty {{
    position: absolute;
    inset: 0;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    padding: 32px;
    color: var(--text-muted);
    pointer-events: none;
  }}

  .graph-empty strong {{
    font-family: var(--serif);
    font-size: 16px;
    color: var(--text-dim);
    margin-bottom: 6px;
    font-weight: 500;
  }}

  .graph-tooltip {{
    position: absolute;
    pointer-events: none;
    background: rgba(13, 17, 25, 0.96);
    border: 1px solid var(--border-strong);
    border-radius: 6px;
    padding: 8px 10px;
    font-size: 11px;
    color: var(--text);
    box-shadow: 0 10px 24px rgba(0, 0, 0, 0.5);
    max-width: 240px;
    z-index: 10;
    display: none;
  }}

  .graph-tooltip .tt-title {{
    font-family: var(--mono);
    font-weight: 600;
    color: var(--accent-core);
    margin-bottom: 3px;
  }}

  .graph-tooltip .tt-meta {{
    font-family: var(--mono);
    font-size: 10px;
    color: var(--text-dim);
    margin-bottom: 4px;
  }}

  .graph-tooltip .tt-neighbors {{
    font-size: 11px;
    color: var(--text-muted);
  }}

  .graph-legend {{
    position: absolute;
    left: 14px;
    bottom: 12px;
    font-family: var(--mono);
    font-size: 10px;
    color: var(--text-muted);
    background: rgba(9, 11, 16, 0.78);
    border: 1px solid var(--border);
    padding: 4px 9px;
    border-radius: 5px;
    pointer-events: none;
  }}

  /* Right: Encounter Inspector */
  .inspector {{
    background: var(--bg-elev);
    border-left: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    min-height: 0;
  }}

  .controls {{
    padding: 10px 14px;
    border-bottom: 1px solid var(--border);
    display: flex;
    flex-direction: column;
    gap: 8px;
    flex-shrink: 0;
  }}

  .search-row {{
    display: flex;
    gap: 8px;
    align-items: center;
  }}

  .search-input {{
    flex: 1;
    background: var(--bg);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 7px 10px;
    color: var(--text);
    font-family: var(--sans);
    font-size: 12px;
    outline: none;
    transition: border-color 0.15s;
  }}

  .search-input:focus {{ border-color: var(--accent-standard); }}
  .search-input::placeholder {{ color: var(--text-muted); }}

  .filter-row {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }}

  .tier-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }}

  .pill {{
    font-family: var(--mono);
    font-size: 10px;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    background: var(--bg);
    color: var(--text-dim);
    border: 1px solid var(--border);
    border-radius: 999px;
    padding: 3px 9px;
    cursor: pointer;
    transition: all 0.15s;
  }}

  .pill:hover {{ border-color: var(--border-strong); color: var(--text); }}
  .pill.active[data-tier="all"] {{ border-color: var(--text-dim); color: var(--text); background: rgba(255,255,255,0.08); }}
  .pill.active[data-tier="core"] {{ border-color: var(--accent-core); color: var(--accent-core); background: rgba(245,184,65,0.12); }}
  .pill.active[data-tier="standard"] {{ border-color: var(--accent-standard); color: var(--accent-standard); background: rgba(56,189,248,0.12); }}
  .pill.active[data-tier="passing"] {{ border-color: var(--accent-passing); color: var(--text); background: rgba(148,163,184,0.15); }}

  .perspective-pills {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }}
  .pill.active[data-perspective="all"] {{ border-color: var(--text-dim); color: var(--text); background: rgba(255,255,255,0.08); }}
  .pill.active[data-perspective="user"] {{ border-color: var(--persp-user); color: var(--persp-user); background: rgba(96,165,250,0.14); }}
  .pill.active[data-perspective="agent"] {{ border-color: var(--persp-agent); color: var(--persp-agent); background: rgba(45,212,191,0.14); }}
  .pill.active[data-perspective="agent_thought"] {{ border-color: var(--persp-thought); color: var(--persp-thought); background: rgba(167,139,250,0.14); }}
  .pill.active[data-perspective="agent_opinion"] {{ border-color: var(--persp-opinion); color: var(--persp-opinion); background: rgba(251,146,60,0.14); }}
  .pill.active[data-perspective="shared_bond"] {{ border-color: var(--persp-bond); color: var(--persp-bond); background: rgba(251,113,133,0.14); }}

  .active-filters {{
    display: flex;
    flex-wrap: wrap;
    gap: 5px;
  }}

  .filter-chip {{
    font-family: var(--mono);
    font-size: 10px;
    background: rgba(129, 140, 248, 0.14);
    border: 1px solid rgba(129, 140, 248, 0.4);
    color: #c7d2fe;
    padding: 2px 8px;
    border-radius: 4px;
    cursor: pointer;
    display: inline-flex;
    align-items: center;
    gap: 5px;
  }}

  .cards-scroll {{
    flex: 1;
    overflow-y: auto;
    padding: 12px 14px;
    display: flex;
    flex-direction: column;
    gap: 10px;
  }}

  .card {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-left-width: 3px;
    border-radius: 7px;
    padding: 10px 12px;
    display: flex;
    flex-direction: column;
    gap: 7px;
    transition: background 0.15s, border-color 0.15s;
  }}

  .card:hover {{ background: var(--bg-card-hover); border-color: var(--border-strong); }}
  .card.tier-core {{ border-left-color: var(--accent-core); }}
  .card.tier-standard {{ border-left-color: var(--accent-standard); }}
  .card.tier-passing {{ border-left-color: var(--accent-passing); }}
  .card.tier-noise {{ border-left-color: var(--accent-noise); }}
  .card.superseded {{ opacity: 0.72; }}

  .card-top {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
  }}

  .card-badges {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    gap: 5px;
  }}

  .badge {{
    font-family: var(--mono);
    font-size: 9px;
    text-transform: uppercase;
    letter-spacing: 0.07em;
    padding: 2px 6px;
    border-radius: 4px;
    border: 1px solid transparent;
  }}

  .badge-core {{ color: var(--accent-core); background: rgba(245, 184, 65, 0.12); border-color: rgba(245, 184, 65, 0.3); }}
  .badge-standard {{ color: var(--accent-standard); background: rgba(56, 189, 248, 0.12); border-color: rgba(56, 189, 248, 0.3); }}
  .badge-passing {{ color: var(--accent-passing); background: rgba(148, 163, 184, 0.12); border-color: rgba(148, 163, 184, 0.25); }}
  .badge-noise {{ color: var(--text-muted); background: rgba(100, 116, 139, 0.12); border-color: rgba(100, 116, 139, 0.25); }}

  .badge-kind {{
    color: var(--text-dim);
    background: rgba(255, 255, 255, 0.04);
    border-color: var(--border);
  }}

  .badge-active {{
    color: var(--accent-active);
    background: rgba(52, 211, 153, 0.1);
    border-color: rgba(52, 211, 153, 0.3);
  }}

  .badge-superseded {{
    color: var(--accent-superseded);
    background: rgba(248, 113, 113, 0.1);
    border-color: rgba(248, 113, 113, 0.3);
  }}

  .badge-persp-user {{ color: var(--persp-user); background: rgba(96, 165, 250, 0.12); border-color: rgba(96, 165, 250, 0.32); }}
  .badge-persp-agent {{ color: var(--persp-agent); background: rgba(45, 212, 191, 0.12); border-color: rgba(45, 212, 191, 0.32); }}
  .badge-persp-thought {{ color: var(--persp-thought); background: rgba(167, 139, 250, 0.14); border-color: rgba(167, 139, 250, 0.36); }}
  .badge-persp-opinion {{ color: var(--persp-opinion); background: rgba(251, 146, 60, 0.14); border-color: rgba(251, 146, 60, 0.36); }}
  .badge-persp-bond {{ color: var(--persp-bond); background: rgba(251, 113, 133, 0.14); border-color: rgba(251, 113, 133, 0.36); }}

  .card-score {{
    font-family: var(--mono);
    font-size: 10px;
    color: var(--text-dim);
  }}

  .card-text {{
    font-size: 13px;
    color: var(--text);
    line-height: 1.48;
    word-break: break-word;
  }}

  .card-context {{
    font-family: var(--mono);
    font-size: 10px;
    color: #c4b5fd;
    background: rgba(167, 139, 250, 0.08);
    border: 1px solid rgba(167, 139, 250, 0.22);
    border-radius: 4px;
    padding: 3px 7px;
    word-break: break-word;
  }}

  .card-facets {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }}

  .facet-chip {{
    font-family: var(--mono);
    font-size: 9.5px;
    color: var(--text-dim);
    background: rgba(255, 255, 255, 0.03);
    border: 1px dashed var(--border-strong);
    border-radius: 4px;
    padding: 1px 6px;
  }}

  .parent-link {{
    font-family: var(--mono);
    font-size: 9.5px;
    color: var(--accent-synapse);
    background: rgba(129, 140, 248, 0.08);
    border: 1px solid rgba(129, 140, 248, 0.25);
    border-radius: 4px;
    padding: 1px 5px;
    cursor: pointer;
  }}
  .parent-link:hover {{ border-color: var(--accent-synapse); color: var(--text); }}

  .card-meta {{
    display: flex;
    flex-wrap: wrap;
    align-items: center;
    justify-content: space-between;
    gap: 6px;
    font-family: var(--mono);
    font-size: 10px;
    color: var(--text-muted);
  }}

  .shelf-tags {{
    display: flex;
    flex-wrap: wrap;
    gap: 4px;
  }}

  .shelf-tag {{
    font-family: var(--mono);
    font-size: 10px;
    color: #93c5fd;
    background: rgba(56, 189, 248, 0.08);
    border: 1px solid rgba(56, 189, 248, 0.22);
    border-radius: 4px;
    padding: 1px 6px;
    cursor: pointer;
  }}

  .shelf-tag:hover {{ border-color: var(--accent-standard); color: var(--text); }}

  .empty-state {{
    padding: 36px 16px;
    text-align: center;
    color: var(--text-muted);
    font-family: var(--serif);
    font-size: 14px;
  }}

  /* Emergent Self Drawer */
  .emergent-backdrop {{
    position: fixed;
    inset: 0;
    background: rgba(5, 7, 11, 0.68);
    backdrop-filter: blur(2px);
    z-index: 40;
    display: none;
  }}
  .emergent-backdrop.open {{ display: block; }}

  .emergent-drawer {{
    position: fixed;
    top: 0;
    right: 0;
    bottom: 0;
    width: min(540px, 94vw);
    background: #0c1018;
    border-left: 1px solid var(--border-strong);
    box-shadow: -16px 0 40px rgba(0, 0, 0, 0.6);
    z-index: 50;
    display: none;
    flex-direction: column;
  }}
  .emergent-drawer.open {{ display: flex; }}

  .emergent-header {{
    padding: 16px 18px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: flex-start;
    justify-content: space-between;
    gap: 12px;
    background: linear-gradient(180deg, #121725 0%, #0c1018 100%);
  }}
  .emergent-kicker {{
    font-family: var(--mono);
    font-size: 9.5px;
    letter-spacing: 0.14em;
    text-transform: uppercase;
    color: var(--persp-thought);
    margin-bottom: 4px;
  }}
  .emergent-title {{
    font-family: var(--serif);
    font-size: 19px;
    font-weight: 600;
    color: var(--text);
  }}
  .emergent-sub {{
    font-size: 12px;
    color: var(--text-dim);
    margin-top: 2px;
  }}
  .emergent-body {{
    flex: 1;
    overflow-y: auto;
    padding: 14px 18px 22px;
    display: flex;
    flex-direction: column;
    gap: 16px;
  }}
  .emergent-kpis {{
    display: grid;
    grid-template-columns: repeat(4, minmax(0, 1fr));
    gap: 8px;
  }}
  .emergent-kpi {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 8px 10px;
  }}
  .emergent-kpi-label {{
    font-family: var(--mono);
    font-size: 9px;
    text-transform: uppercase;
    color: var(--text-muted);
  }}
  .emergent-kpi-val {{
    font-family: var(--mono);
    font-size: 15px;
    font-weight: 600;
    margin-top: 2px;
  }}
  .emergent-section {{
    display: flex;
    flex-direction: column;
    gap: 8px;
  }}
  .emergent-sec-head {{
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 8px;
    border-bottom: 1px solid var(--border);
    padding-bottom: 5px;
  }}
  .emergent-sec-title {{
    font-family: var(--mono);
    font-size: 10.5px;
    text-transform: uppercase;
    letter-spacing: 0.1em;
    color: var(--text-dim);
  }}
  .emergent-card {{
    background: var(--bg-card);
    border: 1px solid var(--border);
    border-radius: 6px;
    padding: 9px 11px;
    display: flex;
    flex-direction: column;
    gap: 5px;
  }}
</style>
</head>
<body>
  <header class="hud">
    <div class="brand">
      <span class="brand-kicker">Memory-Arch</span>
      <h1 class="brand-title">Brain &amp; Vault Explorer</h1>
    </div>
    <div class="telemetry-grid">
      <div class="metric">
        <span class="metric-label">Encounters</span>
        <span class="metric-val">{total_encounters}</span>
      </div>
      <div class="metric">
        <span class="metric-label">Active</span>
        <span class="metric-val active">{active_memories}</span>
      </div>
      <div class="metric">
        <span class="metric-label">Passing Kept</span>
        <span class="metric-val std">{passing_memories}</span>
      </div>
      <div class="metric">
        <span class="metric-label">Core</span>
        <span class="metric-val core">{core_memories}</span>
      </div>
      <div class="metric">
        <span class="metric-label">Noise Skipped</span>
        <span class="metric-val muted">{noise_skipped}</span>
      </div>
      <div class="metric">
        <span class="metric-label">Vaults / Shelves</span>
        <span class="metric-val">{vaults_shelves_display}</span>
      </div>
      <div class="metric">
        <span class="metric-label">Jev Calls</span>
        <span class="metric-val">{jev_live_calls}</span>
      </div>
      <div class="metric">
        <span class="metric-label">Cache Hits</span>
        <span class="metric-val">{jev_cache_hits}</span>
      </div>
      <div class="metric" title="{tokens_display}">
        <span class="metric-label">Est. Cost</span>
        <span class="metric-val core">{cost_display}</span>
      </div>
      <button class="emergent-trigger" id="toggle-emergent-self" type="button">
        <span class="emergent-dot"></span>
        <span>Emergent Self</span>
        <span class="count-pill" id="emergent-count">0</span>
      </button>
    </div>
  </header>

  <section class="immediate-surface" id="immediate-surface">
    <div class="surface-header">
      <div class="surface-title-group">
        <span class="pulse-dot"></span>
        <span class="surface-title">Immediate Surface</span>
        <span class="surface-meta" id="surface-meta">0 recent</span>
      </div>
      <button class="mini-btn" id="toggle-surface" type="button">Hide</button>
    </div>
    <div class="surface-strip" id="surface-strip"></div>
  </section>

  <main class="workspace">
    <aside class="sidebar">
      <div class="pane-header">
        <span class="pane-title">Vaults &amp; Shelves</span>
        <span class="count-pill" id="vault-count-badge">0</span>
      </div>
      <div class="sidebar-scroll" id="sidebar-tree"></div>
    </aside>

    <section class="graph-pane">
      <div class="pane-header">
        <span class="pane-title">Synaptic Hebbian Graph</span>
        <div class="graph-toolbar">
          <button class="mini-btn active" id="toggle-labels" type="button">Labels</button>
          <button class="mini-btn" id="reset-graph" type="button">Reset View</button>
        </div>
      </div>
      <div class="canvas-wrap">
        <canvas id="synapse-canvas"></canvas>
        <div class="graph-empty" id="graph-empty" style="display:none;">
          <strong>No synaptic edges recorded yet</strong>
          <span>Co-occurring concepts will illuminate Hebbian pathways here.</span>
        </div>
        <div class="graph-tooltip" id="graph-tooltip"></div>
        <div class="graph-legend" id="graph-legend">Hover to inspect &middot; Click node to filter encounters &middot; Drag to arrange</div>
      </div>
    </section>

    <section class="inspector">
      <div class="pane-header">
        <span class="pane-title">Encounter Inspector</span>
        <span class="count-pill" id="match-count">0 / 0</span>
      </div>
      <div class="controls">
        <div class="search-row">
          <input id="search-input" class="search-input" type="search" placeholder="Filter text, speaker, shelf, perspective, or concept...">
        </div>
        <div class="filter-row">
          <div class="tier-pills" id="tier-pills">
            <button class="pill active" data-tier="all" type="button">All</button>
            <button class="pill" data-tier="core" type="button">Core</button>
            <button class="pill" data-tier="standard" type="button">Standard</button>
            <button class="pill" data-tier="passing" type="button">Passing</button>
          </div>
          <button class="mini-btn" id="toggle-superseded" type="button">Active Only: Off</button>
        </div>
        <div class="perspective-pills" id="perspective-pills">
          <button class="pill active" data-perspective="all" type="button">All</button>
          <button class="pill" data-perspective="user" type="button">User</button>
          <button class="pill" data-perspective="agent" type="button">Agent</button>
          <button class="pill" data-perspective="agent_thought" type="button">Thought</button>
          <button class="pill" data-perspective="agent_opinion" type="button">Opinion</button>
          <button class="pill" data-perspective="shared_bond" type="button">Bond</button>
        </div>
        <div class="active-filters" id="active-filters"></div>
      </div>
      <div class="cards-scroll" id="cards-list"></div>
    </section>
  </main>

  <div class="emergent-backdrop" id="emergent-backdrop"></div>
  <aside class="emergent-drawer" id="emergent-drawer" aria-hidden="true">
    <div class="emergent-header">
      <div>
        <div class="emergent-kicker">Zero SOUL.md &middot; Emergent From Encounters</div>
        <h2 class="emergent-title">Emergent Self</h2>
        <div class="emergent-sub">Dynamic agent identity, opinions, and shared relational bond synthesized from self/* shelves &amp; agent perspectives.</div>
      </div>
      <button class="mini-btn" id="close-emergent-self" type="button">Close &times;</button>
    </div>
    <div class="emergent-body" id="emergent-body"></div>
  </aside>

  <script>
    const VAULTS = {vaults_json};
    const ENCOUNTERS = {encounters_json};
    const SYNAPSES = {synapses_json};
    const STATS = {stats_json};

    const state = {{
      selectedScope: null, // null = all, or "vault" / "vault/shelf"
      selectedTier: "all",
      selectedPerspective: "all",
      activeOnly: false,
      search: "",
      pinnedConcept: null,
      pinnedEncounterId: null,
      surfaceCollapsed: false,
      emergentOpen: false,
      showLabels: true,
    }};

    function esc(v) {{
      return String(v ?? "")
        .replace(/&/g, "&amp;")
        .replace(/</g, "&lt;")
        .replace(/>/g, "&gt;")
        .replace(/"/g, "&quot;")
        .replace(/'/g, "&#39;");
    }}

    function getPerspective(card) {{
      const raw = card && card.perspective ? String(card.perspective).toLowerCase().trim() : "";
      if (raw) {{
        if (raw === "thought") return "agent_thought";
        if (raw === "opinion") return "agent_opinion";
        if (raw === "bond") return "shared_bond";
        if (raw === "assistant") return "agent";
        return raw;
      }}
      const shelves = Array.isArray(card && card.shelves) ? card.shelves : [];
      if (shelves.some((s) => s === "self/bond" || s.startsWith("self/bond"))) return "shared_bond";
      if (shelves.some((s) => s === "self/opinions" || s.startsWith("self/opinions"))) return "agent_opinion";
      if (shelves.some((s) => s === "self/thoughts" || s === "self/identity" || s.startsWith("self/"))) return "agent_thought";
      const role = String((card && card.role) || "").toLowerCase();
      const speaker = String((card && card.speaker) || "").toLowerCase();
      if (role === "assistant" || role === "agent" || speaker === "assistant" || speaker === "agent") return "agent";
      return "user";
    }}

    function perspectiveMeta(persp) {{
      switch (persp) {{
        case "agent":
          return {{ label: "agent", cls: "badge-persp-agent" }};
        case "agent_thought":
          return {{ label: "thought", cls: "badge-persp-thought" }};
        case "agent_opinion":
          return {{ label: "opinion", cls: "badge-persp-opinion" }};
        case "shared_bond":
          return {{ label: "bond", cls: "badge-persp-bond" }};
        case "user":
        default:
          return {{ label: persp || "user", cls: "badge-persp-user" }};
      }}
    }}

    function isEmergentSelfCard(card) {{
      const shelves = Array.isArray(card && card.shelves) ? card.shelves : [];
      if (shelves.some((s) => String(s).startsWith("self/"))) return true;
      const persp = getPerspective(card);
      return persp === "agent_thought" || persp === "agent_opinion" || persp === "shared_bond" || persp === "agent";
    }}

    function matchesScope(card, scope) {{
      if (!scope) return true;
      const shelves = Array.isArray(card.shelves) ? card.shelves : [];
      if (scope.includes("/")) {{
        return shelves.includes(scope);
      }}
      return shelves.some((s) => s === scope || s.startsWith(scope + "/"));
    }}

    function getFilteredEncounters() {{
      const q = state.search.trim().toLowerCase();
      const concept = state.pinnedConcept ? state.pinnedConcept.toLowerCase() : null;
      return ENCOUNTERS.filter((card) => {{
        if (!matchesScope(card, state.selectedScope)) return false;
        if (state.selectedTier !== "all" && card.tier !== state.selectedTier) return false;
        const persp = getPerspective(card);
        if (state.selectedPerspective !== "all" && persp !== state.selectedPerspective) return false;
        if (state.pinnedEncounterId && card.id !== state.pinnedEncounterId) return false;
        if (state.activeOnly && !card.active) return false;

        const haystackParts = [
          card.text,
          card.speaker,
          card.role,
          persp,
          card.kind,
          card.tier,
          card.id,
          card.bound_context,
          card.parent_encounter_id,
          ...(Array.isArray(card.shelves) ? card.shelves : []),
          ...(Array.isArray(card.active_facets) ? card.active_facets : []),
          ...(Array.isArray(card.entities) ? card.entities : []),
        ];
        const haystack = haystackParts.filter(Boolean).join(" ").toLowerCase();
        if (concept && !haystack.includes(concept)) return false;
        if (q && !haystack.includes(q)) return false;
        return true;
      }});
    }}

    function renderSidebar() {{
      const tree = document.getElementById("sidebar-tree");
      document.getElementById("vault-count-badge").textContent = String(VAULTS.length);

      let html = `
        <button class="all-btn ${{state.selectedScope === null ? "selected" : ""}}" data-scope="">
          <span>All Memories</span>
          <span class="count-pill">${{ENCOUNTERS.length}}</span>
        </button>
      `;

      for (const vault of VAULTS) {{
        const vaultSelected = state.selectedScope === vault.slug;
        const shelves = Array.isArray(vault.shelves) ? vault.shelves : [];
        const vaultCount = shelves.reduce((acc, s) => acc + (Number(s.item_count) || 0), 0);
        html += `
          <div class="vault-group">
            <button class="vault-btn ${{vaultSelected ? "selected" : ""}}" data-scope="${{esc(vault.slug)}}">
              <div class="vault-head">
                <span class="vault-name">${{esc(vault.title || vault.slug)}}</span>
                <span class="count-pill">${{vaultCount}}</span>
              </div>
              <span class="vault-slug">${{esc(vault.slug)}}</span>
              ${{vault.description ? `<span class="vault-desc">${{esc(vault.description)}}</span>` : ""}}
            </button>
            <div class="shelf-list">
              ${{shelves.map((shelf) => `
                <button
                  class="shelf-btn ${{state.selectedScope === shelf.path ? "selected" : ""}}"
                  data-scope="${{esc(shelf.path)}}"
                  title="${{esc(shelf.description || shelf.path)}}"
                >
                  <span>${{esc(shelf.slug)}}</span>
                  <span class="count-pill">${{Number(shelf.item_count) || 0}}</span>
                </button>
              `).join("")}}
            </div>
          </div>
        `;
      }}

      tree.innerHTML = html;
      tree.querySelectorAll("[data-scope]").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          const next = btn.getAttribute("data-scope") || null;
          state.selectedScope = state.selectedScope === next ? null : next;
          renderAll();
        }});
      }});
    }}

    function renderActiveFilters() {{
      const box = document.getElementById("active-filters");
      const chips = [];
      if (state.selectedScope) {{
        chips.push(`<button class="filter-chip" data-clear="scope" type="button">shelf: ${{esc(state.selectedScope)}} &times;</button>`);
      }}
      if (state.selectedPerspective !== "all") {{
        chips.push(`<button class="filter-chip" data-clear="perspective" type="button">perspective: ${{esc(perspectiveMeta(state.selectedPerspective).label)}} &times;</button>`);
      }}
      if (state.pinnedConcept) {{
        chips.push(`<button class="filter-chip" data-clear="concept" type="button">concept: ${{esc(state.pinnedConcept)}} &times;</button>`);
      }}
      if (state.pinnedEncounterId) {{
        chips.push(`<button class="filter-chip" data-clear="encounter" type="button">encounter: #${{esc(String(state.pinnedEncounterId).slice(0, 8))}} &times;</button>`);
      }}
      box.innerHTML = chips.join("");
      box.querySelectorAll("[data-clear]").forEach((el) => {{
        el.addEventListener("click", () => {{
          const kind = el.getAttribute("data-clear");
          if (kind === "scope") state.selectedScope = null;
          if (kind === "perspective") {{
            state.selectedPerspective = "all";
            syncPerspectivePills();
          }}
          if (kind === "concept") state.pinnedConcept = null;
          if (kind === "encounter") state.pinnedEncounterId = null;
          renderAll();
        }});
      }});
    }}

    function syncPerspectivePills() {{
      document.getElementById("perspective-pills").querySelectorAll("[data-perspective]").forEach((p) => {{
        p.classList.toggle("active", p.getAttribute("data-perspective") === state.selectedPerspective);
      }});
    }}

    function formatRelativeAge(deltaMs) {{
      if (!Number.isFinite(deltaMs) || deltaMs < 0) return "recent";
      const mins = Math.floor(deltaMs / 60000);
      if (mins < 1) return "just now";
      if (mins < 60) return `${{mins}}m ago`;
      const hrs = Math.floor(mins / 60);
      if (hrs < 24) return `${{hrs}}h ago`;
      return `${{Math.floor(hrs / 24)}}d ago`;
    }}

    function renderImmediateSurface() {{
      const strip = document.getElementById("surface-strip");
      const meta = document.getElementById("surface-meta");
      if (ENCOUNTERS.length === 0) {{
        meta.textContent = "0 recent";
        strip.innerHTML = `<div class="surface-meta">No encounters recorded yet.</div>`;
        return;
      }}

      const withTs = ENCOUNTERS.map((card, idx) => {{
        const ts = Date.parse(card.recorded_at || "");
        return {{ card, idx, ts }};
      }});
      withTs.sort((a, b) => {{
        const aOk = Number.isFinite(a.ts);
        const bOk = Number.isFinite(b.ts);
        if (aOk && bOk && b.ts !== a.ts) return b.ts - a.ts;
        if (aOk !== bOk) return bOk ? 1 : -1;
        return b.idx - a.idx;
      }});

      const validMax = withTs.find((x) => Number.isFinite(x.ts));
      const latestMs = validMax ? validMax.ts : NaN;
      const thirtyMinMs = 30 * 60 * 1000;
      const within30m = Number.isFinite(latestMs)
        ? withTs.filter((x) => Number.isFinite(x.ts) && latestMs - x.ts <= thirtyMinMs)
        : [];

      const recent = within30m.length > 0 ? within30m.slice(0, 8) : withTs.slice(0, 6);
      const windowLabel = within30m.length > 0 ? "<= 30m of latest" : "top 6 recent";
      meta.textContent = `${{recent.length}} active · ${{windowLabel}}`;

      strip.innerHTML = recent.map(({{ card, ts }}) => {{
        const persp = getPerspective(card);
        const pm = perspectiveMeta(persp);
        const age = Number.isFinite(latestMs) && Number.isFinite(ts)
          ? formatRelativeAge(latestMs - ts)
          : String(card.recorded_at || "").slice(11, 16) || "recent";
        const shelf = Array.isArray(card.shelves) && card.shelves.length > 0 ? card.shelves[0] : "unfiled";
        const selected = state.pinnedEncounterId === card.id;
        return `
          <button class="surface-card ${{selected ? "selected" : ""}}" data-surface-id="${{esc(card.id)}}" type="button">
            <div class="surface-card-top">
              <span class="badge ${{pm.cls}}">${{esc(pm.label)}}</span>
              <span class="surface-age">${{esc(age)}}</span>
            </div>
            <div class="surface-card-text">${{esc(card.text)}}</div>
            <div class="surface-card-foot">
              <span>${{esc(shelf)}}</span>
              <span>#${{esc(String(card.id || "").slice(0, 6))}}</span>
            </div>
          </button>
        `;
      }}).join("");

      strip.querySelectorAll("[data-surface-id]").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          const id = btn.getAttribute("data-surface-id");
          state.pinnedEncounterId = state.pinnedEncounterId === id ? null : id;
          renderAll();
        }});
      }});
    }}

    function renderEmergentSelf() {{
      const selfCards = ENCOUNTERS.filter(isEmergentSelfCard).slice().sort((a, b) => {{
        const ta = Date.parse(a.recorded_at || "") || 0;
        const tb = Date.parse(b.recorded_at || "") || 0;
        return tb - ta;
      }});
      document.getElementById("emergent-count").textContent = String(selfCards.length);

      const body = document.getElementById("emergent-body");
      if (selfCards.length === 0) {{
        body.innerHTML = `
          <div class="empty-state">
            No emergent self memories recorded yet.<br><br>
            As the agent records thoughts, opinions, and relational bonds on <code>self/*</code> shelves or agent perspectives, its dynamic identity materializes here with zero <code>SOUL.md</code>.
          </div>
        `;
        return;
      }}

      const thoughts = [];
      const opinions = [];
      const bonds = [];
      let agentTurns = 0;

      for (const card of selfCards) {{
        const persp = getPerspective(card);
        const shelves = Array.isArray(card.shelves) ? card.shelves : [];
        if (persp === "agent") agentTurns += 1;
        if (persp === "shared_bond" || shelves.some((s) => s.startsWith("self/bond"))) {{
          bonds.push(card);
        }} else if (persp === "agent_opinion" || shelves.some((s) => s.startsWith("self/opinions"))) {{
          opinions.push(card);
        }} else {{
          thoughts.push(card);
        }}
      }}

      const renderSection = (title, perspFilter, items) => {{
        const cardsHtml = items.length === 0
          ? `<div class="surface-meta">No entries yet.</div>`
          : items.slice(0, 12).map((c) => {{
              const pm = perspectiveMeta(getPerspective(c));
              const dateStr = String(c.recorded_at || "").slice(0, 19).replace("T", " ");
              const facets = Array.isArray(c.active_facets) ? c.active_facets : [];
              return `
                <div class="emergent-card">
                  <div class="card-top">
                    <div class="card-badges">
                      <span class="badge ${{pm.cls}}">${{esc(pm.label)}}</span>
                      <span class="badge badge-kind">${{esc(c.kind || "fact")}}</span>
                    </div>
                    <span class="card-score">${{esc(dateStr)}}</span>
                  </div>
                  <div class="card-text">${{esc(c.text)}}</div>
                  ${{c.bound_context ? `<div class="card-context">bound: ${{esc(c.bound_context)}}</div>` : ""}}
                  ${{facets.length > 0 ? `<div class="card-facets">${{facets.map((f) => `<span class="facet-chip">${{esc(f)}}</span>`).join("")}}</div>` : ""}}
                </div>
              `;
            }}).join("");

        return `
          <section class="emergent-section">
            <div class="emergent-sec-head">
              <span class="emergent-sec-title">${{esc(title)}} (${{items.length}})</span>
              <button class="mini-btn" data-emergent-filter="${{esc(perspFilter)}}" type="button">Inspect</button>
            </div>
            ${{cardsHtml}}
          </section>
        `;
      }};

      body.innerHTML = `
        <div class="emergent-kpis">
          <div class="emergent-kpi">
            <div class="emergent-kpi-label">Thoughts</div>
            <div class="emergent-kpi-val" style="color:var(--persp-thought)">${{thoughts.length}}</div>
          </div>
          <div class="emergent-kpi">
            <div class="emergent-kpi-label">Opinions</div>
            <div class="emergent-kpi-val" style="color:var(--persp-opinion)">${{opinions.length}}</div>
          </div>
          <div class="emergent-kpi">
            <div class="emergent-kpi-label">Bond</div>
            <div class="emergent-kpi-val" style="color:var(--persp-bond)">${{bonds.length}}</div>
          </div>
          <div class="emergent-kpi">
            <div class="emergent-kpi-label">Agent Turns</div>
            <div class="emergent-kpi-val" style="color:var(--persp-agent)">${{agentTurns}}</div>
          </div>
        </div>
        ${{renderSection("Dynamic Identity & Thoughts", "agent_thought", thoughts)}}
        ${{renderSection("Emerging Opinions & Stances", "agent_opinion", opinions)}}
        ${{renderSection("Relational Bond", "shared_bond", bonds)}}
      `;

      body.querySelectorAll("[data-emergent-filter]").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          state.selectedPerspective = btn.getAttribute("data-emergent-filter") || "all";
          state.emergentOpen = false;
          syncEmergentDrawer();
          syncPerspectivePills();
          renderAll();
        }});
      }});
    }}

    function renderCards() {{
      const list = document.getElementById("cards-list");
      const filtered = getFilteredEncounters();
      document.getElementById("match-count").textContent = `${{filtered.length}} / ${{ENCOUNTERS.length}}`;

      if (filtered.length === 0) {{
        list.innerHTML = `<div class="empty-state">No encounters match the current filters.</div>`;
        return;
      }}

      list.innerHTML = filtered.map((card) => {{
        const tier = (card.tier || "standard").toLowerCase();
        const isActive = Boolean(card.active);
        const persp = getPerspective(card);
        const pm = perspectiveMeta(persp);
        const shelves = Array.isArray(card.shelves) ? card.shelves : [];
        const facets = Array.isArray(card.active_facets) ? card.active_facets : [];
        const dateStr = String(card.recorded_at || "").slice(0, 19).replace("T", " ");
        const shortId = String(card.id || "").slice(0, 8);
        const supText = card.superseded_by ? ` -> ${{String(card.superseded_by).slice(0, 8)}}` : "";
        const scoreVal = typeof card.score === "number" ? card.score.toFixed(2) : "0.00";

        return `
          <article class="card tier-${{esc(tier)}} ${{isActive ? "" : "superseded"}}">
            <div class="card-top">
              <div class="card-badges">
                <span class="badge badge-${{esc(tier)}}">${{esc(tier)}}</span>
                <span class="badge ${{pm.cls}}">${{esc(pm.label)}}</span>
                <span class="badge badge-kind">${{esc(card.kind || "fact")}}</span>
                <span class="badge ${{isActive ? "badge-active" : "badge-superseded"}}">${{isActive ? "active" : "superseded" + esc(supText)}}</span>
              </div>
              <span class="card-score">score ${{scoreVal}}</span>
            </div>
            <div class="card-text">${{esc(card.text)}}</div>
            ${{card.bound_context ? `<div class="card-context">bound: ${{esc(card.bound_context)}}</div>` : ""}}
            ${{facets.length > 0 ? `<div class="card-facets">${{facets.map((f) => `<span class="facet-chip">${{esc(f)}}</span>`).join("")}}</div>` : ""}}
            <div class="shelf-tags">
              ${{shelves.map((s) => `<button class="shelf-tag" data-shelf-tag="${{esc(s)}}" type="button">${{esc(s)}}</button>`).join("")}}
              ${{card.parent_encounter_id ? `<button class="parent-link" data-parent-id="${{esc(card.parent_encounter_id)}}" type="button">&crarr; parent #${{esc(String(card.parent_encounter_id).slice(0, 8))}}</button>` : ""}}
            </div>
            <div class="card-meta">
              <span>${{esc(card.speaker || "user")}} (${{esc(card.role || "user")}})</span>
              <span>${{esc(dateStr)}} &middot; #${{esc(shortId)}}</span>
            </div>
          </article>
        `;
      }}).join("");

      list.querySelectorAll("[data-shelf-tag]").forEach((tag) => {{
        tag.addEventListener("click", () => {{
          const s = tag.getAttribute("data-shelf-tag");
          state.selectedScope = state.selectedScope === s ? null : s;
          renderAll();
        }});
      }});

      list.querySelectorAll("[data-parent-id]").forEach((btn) => {{
        btn.addEventListener("click", () => {{
          const pid = btn.getAttribute("data-parent-id");
          state.pinnedEncounterId = state.pinnedEncounterId === pid ? null : pid;
          renderAll();
        }});
      }});
    }}

    /* Synaptic Hebbian Graph (HTML5 Canvas) */
    const canvas = document.getElementById("synapse-canvas");
    const ctx = canvas.getContext("2d");
    const tooltip = document.getElementById("graph-tooltip");
    const graphEmpty = document.getElementById("graph-empty");

    let graphNodes = [];
    let graphEdges = [];
    let hoveredNode = null;
    let draggedNode = null;
    let dragMoved = false;
    let view = {{ x: 0, y: 0, scale: 1 }};
    let isPanning = false;
    let panStart = {{ x: 0, y: 0 }};

    function buildGraphData() {{
      const nodeMap = new Map();
      const edges = [];
      let maxWeight = 1;

      for (const item of SYNAPSES) {{
        if (!Array.isArray(item) || item.length < 3) continue;
        const src = String(item[0]);
        const dst = String(item[1]);
        const w = Math.max(0.05, Number(item[2]) || 0.1);
        if (w > maxWeight) maxWeight = w;

        if (!nodeMap.has(src)) nodeMap.set(src, {{ id: src, degree: 0, totalWeight: 0, neighbors: [] }});
        if (!nodeMap.has(dst)) nodeMap.set(dst, {{ id: dst, degree: 0, totalWeight: 0, neighbors: [] }});

        const a = nodeMap.get(src);
        const b = nodeMap.get(dst);
        a.degree += 1; a.totalWeight += w; a.neighbors.push({{ id: dst, weight: w }});
        b.degree += 1; b.totalWeight += w; b.neighbors.push({{ id: src, weight: w }});
        edges.push({{ source: a, target: b, weight: w }});
      }}

      const nodes = Array.from(nodeMap.values());
      const n = nodes.length;
      const radius = Math.max(110, Math.min(240, n * 14));
      nodes.forEach((node, idx) => {{
        const angle = (idx / Math.max(1, n)) * Math.PI * 2;
        const ring = radius * (0.65 + 0.35 * ((idx % 3) / 2));
        node.x = Math.cos(angle) * ring;
        node.y = Math.sin(angle) * ring;
        node.vx = 0;
        node.vy = 0;
        node.r = Math.min(18, 5.5 + Math.sqrt(node.totalWeight) * 2.4);
        node.neighbors.sort((u, v) => v.weight - u.weight);
      }});

      graphNodes = nodes;
      graphEdges = edges.map((e) => ({{ ...e, norm: e.weight / maxWeight }}));
      graphEmpty.style.display = n === 0 ? "flex" : "none";
      document.getElementById("graph-legend").textContent = n === 0
        ? "No synaptic links yet"
        : `${{n}} concepts · ${{edges.length}} synapses · Hover to inspect · Click node to filter`;
    }}

    function resizeCanvas() {{
      const wrap = canvas.parentElement;
      const dpr = window.devicePixelRatio || 1;
      const w = wrap.clientWidth;
      const h = wrap.clientHeight;
      canvas.width = Math.max(1, Math.floor(w * dpr));
      canvas.height = Math.max(1, Math.floor(h * dpr));
      ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    }}

    function stepPhysics() {{
      const n = graphNodes.length;
      if (n === 0) return;

      // Gentle radial pull + repulsion + spring edges
      for (let i = 0; i < n; i++) {{
        const a = graphNodes[i];
        a.vx += -a.x * 0.0025;
        a.vy += -a.y * 0.0025;
        for (let j = i + 1; j < n; j++) {{
          const b = graphNodes[j];
          const dx = a.x - b.x;
          const dy = a.y - b.y;
          const distSq = dx * dx + dy * dy + 25;
          const force = 520 / distSq;
          const dist = Math.sqrt(distSq);
          const fx = (dx / dist) * force;
          const fy = (dy / dist) * force;
          a.vx += fx; a.vy += fy;
          b.vx -= fx; b.vy -= fy;
        }}
      }}

      for (const e of graphEdges) {{
        const dx = e.target.x - e.source.x;
        const dy = e.target.y - e.source.y;
        const dist = Math.sqrt(dx * dx + dy * dy) || 1;
        const targetDist = 115 - e.norm * 45;
        const pull = (dist - targetDist) * (0.006 + e.norm * 0.008);
        const fx = (dx / dist) * pull;
        const fy = (dy / dist) * pull;
        e.source.vx += fx; e.source.vy += fy;
        e.target.vx -= fx; e.target.vy -= fy;
      }}

      for (const node of graphNodes) {{
        if (node === draggedNode) {{
          node.vx = 0; node.vy = 0;
          continue;
        }}
        node.vx *= 0.84;
        node.vy *= 0.84;
        node.x += node.vx;
        node.y += node.vy;
      }}
    }}

    function drawGraph() {{
      const w = canvas.clientWidth;
      const h = canvas.clientHeight;
      ctx.clearRect(0, 0, w, h);

      if (graphNodes.length > 0) {{
        stepPhysics();
      }}

      ctx.save();
      ctx.translate(w / 2 + view.x, h / 2 + view.y);
      ctx.scale(view.scale, view.scale);

      const focusId = hoveredNode ? hoveredNode.id : state.pinnedConcept;
      const neighborSet = new Set();
      if (focusId) {{
        neighborSet.add(focusId);
        for (const e of graphEdges) {{
          if (e.source.id === focusId) neighborSet.add(e.target.id);
          if (e.target.id === focusId) neighborSet.add(e.source.id);
        }}
      }}

      for (const e of graphEdges) {{
        const highlighted = focusId && (e.source.id === focusId || e.target.id === focusId);
        const dimmed = focusId && !highlighted;
        ctx.beginPath();
        ctx.moveTo(e.source.x, e.source.y);
        ctx.lineTo(e.target.x, e.target.y);
        ctx.lineWidth = (highlighted ? 1.8 : 0.8) + e.norm * 2.6;
        ctx.strokeStyle = highlighted
          ? `rgba(245, 184, 65, ${{0.55 + e.norm * 0.4}})`
          : dimmed
            ? "rgba(129, 140, 248, 0.07)"
            : `rgba(129, 140, 248, ${{0.16 + e.norm * 0.45}})`;
        ctx.stroke();
      }}

      for (const node of graphNodes) {{
        const isFocus = node.id === focusId;
        const isNeighbor = neighborSet.has(node.id);
        const dimmed = focusId && !isNeighbor;

        ctx.beginPath();
        ctx.arc(node.x, node.y, node.r, 0, Math.PI * 2);
        ctx.fillStyle = isFocus
          ? "#f5b841"
          : isNeighbor
            ? "#38bdf8"
            : dimmed
              ? "rgba(100, 116, 139, 0.25)"
              : "#6366f1";
        ctx.fill();

        ctx.lineWidth = isFocus ? 2.2 : 1.2;
        ctx.strokeStyle = isFocus ? "#fef3c7" : dimmed ? "rgba(255,255,255,0.08)" : "rgba(226, 232, 240, 0.45)";
        ctx.stroke();

        if (state.showLabels || isFocus || isNeighbor) {{
          ctx.font = `${{isFocus ? "600 11px" : "500 10px"}} ui-monospace, Menlo, monospace`;
          ctx.textAlign = "center";
          ctx.fillStyle = dimmed ? "rgba(148, 163, 184, 0.28)" : "#e2e8f0";
          ctx.fillText(node.id, node.x, node.y - node.r - 5);
        }}
      }}

      ctx.restore();
      requestAnimationFrame(drawGraph);
    }}

    function screenToWorld(clientX, clientY) {{
      const rect = canvas.getBoundingClientRect();
      const sx = clientX - rect.left;
      const sy = clientY - rect.top;
      return {{
        sx,
        sy,
        wx: (sx - rect.width / 2 - view.x) / view.scale,
        wy: (sy - rect.height / 2 - view.y) / view.scale,
      }};
    }}

    function findNodeAt(wx, wy) {{
      for (let i = graphNodes.length - 1; i >= 0; i--) {{
        const n = graphNodes[i];
        const dx = wx - n.x;
        const dy = wy - n.y;
        if (dx * dx + dy * dy <= (n.r + 5) * (n.r + 5)) return n;
      }}
      return null;
    }}

    function updateTooltip(node, sx, sy) {{
      if (!node) {{
        tooltip.style.display = "none";
        return;
      }}
      const topNeighbors = node.neighbors
        .slice(0, 4)
        .map((nb) => `${{esc(nb.id)}} (${{nb.weight.toFixed(2)}})`)
        .join(", ");
      tooltip.innerHTML = `
        <div class="tt-title">${{esc(node.id)}}</div>
        <div class="tt-meta">degree: ${{node.degree}} &middot; weight: ${{node.totalWeight.toFixed(2)}}</div>
        <div class="tt-neighbors">${{topNeighbors ? "links: " + topNeighbors : "isolated"}}</div>
      `;
      tooltip.style.display = "block";
      tooltip.style.left = `${{Math.min(canvas.clientWidth - 220, sx + 14)}}px`;
      tooltip.style.top = `${{Math.max(10, sy - 10)}}px`;
    }}

    canvas.addEventListener("mousedown", (ev) => {{
      const pt = screenToWorld(ev.clientX, ev.clientY);
      const hit = findNodeAt(pt.wx, pt.wy);
      dragMoved = false;
      if (hit) {{
        draggedNode = hit;
      }} else {{
        isPanning = true;
        panStart = {{ x: ev.clientX - view.x, y: ev.clientY - view.y }};
      }}
    }});

    window.addEventListener("mousemove", (ev) => {{
      const pt = screenToWorld(ev.clientX, ev.clientY);
      if (draggedNode) {{
        dragMoved = true;
        draggedNode.x = pt.wx;
        draggedNode.y = pt.wy;
        updateTooltip(draggedNode, pt.sx, pt.sy);
        return;
      }}
      if (isPanning) {{
        view.x = ev.clientX - panStart.x;
        view.y = ev.clientY - panStart.y;
        return;
      }}
      const hit = findNodeAt(pt.wx, pt.wy);
      hoveredNode = hit;
      canvas.style.cursor = hit ? "pointer" : "grab";
      updateTooltip(hit, pt.sx, pt.sy);
    }});

    window.addEventListener("mouseup", () => {{
      if (draggedNode && !dragMoved) {{
        state.pinnedConcept = state.pinnedConcept === draggedNode.id ? null : draggedNode.id;
        renderAll();
      }}
      draggedNode = null;
      isPanning = false;
    }});

    canvas.addEventListener("wheel", (ev) => {{
      ev.preventDefault();
      const factor = ev.deltaY < 0 ? 1.1 : 0.9;
      view.scale = Math.max(0.35, Math.min(3.2, view.scale * factor));
    }}, {{ passive: false }});

    document.getElementById("toggle-labels").addEventListener("click", (ev) => {{
      state.showLabels = !state.showLabels;
      ev.currentTarget.classList.toggle("active", state.showLabels);
    }});

    document.getElementById("reset-graph").addEventListener("click", () => {{
      view = {{ x: 0, y: 0, scale: 1 }};
      state.pinnedConcept = null;
      buildGraphData();
      renderAll();
    }});

    document.getElementById("search-input").addEventListener("input", (ev) => {{
      state.search = ev.target.value;
      renderActiveFilters();
      renderCards();
    }});

    document.getElementById("tier-pills").querySelectorAll("[data-tier]").forEach((pill) => {{
      pill.addEventListener("click", () => {{
        state.selectedTier = pill.getAttribute("data-tier") || "all";
        document.getElementById("tier-pills").querySelectorAll(".pill").forEach((p) => {{
          p.classList.toggle("active", p === pill);
        }});
        renderCards();
      }});
    }});

    document.getElementById("perspective-pills").querySelectorAll("[data-perspective]").forEach((pill) => {{
      pill.addEventListener("click", () => {{
        state.selectedPerspective = pill.getAttribute("data-perspective") || "all";
        syncPerspectivePills();
        renderActiveFilters();
        renderCards();
      }});
    }});

    document.getElementById("toggle-superseded").addEventListener("click", (ev) => {{
      state.activeOnly = !state.activeOnly;
      ev.currentTarget.classList.toggle("active", state.activeOnly);
      ev.currentTarget.textContent = `Active Only: ${{state.activeOnly ? "On" : "Off"}}`;
      renderCards();
    }});

    document.getElementById("toggle-surface").addEventListener("click", (ev) => {{
      state.surfaceCollapsed = !state.surfaceCollapsed;
      document.getElementById("immediate-surface").classList.toggle("collapsed", state.surfaceCollapsed);
      ev.currentTarget.textContent = state.surfaceCollapsed ? "Show" : "Hide";
    }});

    function syncEmergentDrawer() {{
      const drawer = document.getElementById("emergent-drawer");
      const backdrop = document.getElementById("emergent-backdrop");
      drawer.classList.toggle("open", state.emergentOpen);
      backdrop.classList.toggle("open", state.emergentOpen);
      drawer.setAttribute("aria-hidden", state.emergentOpen ? "false" : "true");
    }}

    document.getElementById("toggle-emergent-self").addEventListener("click", () => {{
      state.emergentOpen = !state.emergentOpen;
      syncEmergentDrawer();
    }});
    document.getElementById("close-emergent-self").addEventListener("click", () => {{
      state.emergentOpen = false;
      syncEmergentDrawer();
    }});
    document.getElementById("emergent-backdrop").addEventListener("click", () => {{
      state.emergentOpen = false;
      syncEmergentDrawer();
    }});

    function renderAll() {{
      renderImmediateSurface();
      renderEmergentSelf();
      renderSidebar();
      renderActiveFilters();
      renderCards();
    }}

    window.addEventListener("resize", resizeCanvas);
    resizeCanvas();
    buildGraphData();
    renderAll();
    requestAnimationFrame(drawGraph);
  </script>
</body>
</html>
"####,
        title_text = title_text,
        total_encounters = stats.total_encounters,
        active_memories = stats.active_memories,
        passing_memories = stats.passing_memories,
        core_memories = stats.core_memories,
        noise_skipped = stats.noise_skipped,
        vaults_shelves_display = vaults_shelves_display,
        jev_live_calls = stats.jev_live_calls,
        jev_cache_hits = stats.jev_cache_hits,
        tokens_display = tokens_display,
        cost_display = cost_display,
        vaults_json = vaults_json,
        encounters_json = encounters_json,
        synapses_json = synapses_json,
        stats_json = stats_json,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::model::{MemoryKind, MemoryPerspective, MemoryTier, Shelf};

    #[test]
    fn safe_json_escapes_script_close() {
        let val = vec!["hello </script><script>alert(1)</script>"];
        let encoded = safe_json(&val);
        assert!(!encoded.contains("</script>"));
        assert!(encoded.contains("<\\/script>"));
    }

    #[test]
    fn renders_brain_html_with_telemetry_and_data() {
        let vaults = vec![Vault {
            slug: "work".into(),
            title: "Work".into(),
            description: "Projects & systems".into(),
            shelves: vec![Shelf {
                path: "work/rust".into(),
                vault_slug: "work".into(),
                slug: "rust".into(),
                description: "Rust architecture".into(),
                item_count: 1,
            }],
        }];
        let encounters = vec![RecallCard {
            id: "enc-12345678".into(),
            text: "Use </script> safely".into(),
            speaker: "alice".into(),
            role: "user".into(),
            namespace: "default".into(),
            perspective: MemoryPerspective::User,
            recorded_at: "2026-12-04T09:00:00Z".into(),
            tier: MemoryTier::Core,
            kind: MemoryKind::Rule,
            shelves: vec!["work/rust".into()],
            score: 2.9,
            active: true,
            superseded_by: None,
            parent_encounter_id: None,
            bound_context: None,
            active_facets: vec![],
            attachments: vec![],
            anchored_dates: vec![],
            resolved_context: None,
            mention_count: 1,
        }];
        let synapses = vec![("rust".into(), "memory".into(), 1.5)];
        let stats = LibraryStats {
            total_encounters: 10,
            active_memories: 8,
            active_facets: 9,
            noise_skipped: 2,
            passing_memories: 3,
            core_memories: 2,
            vaults: 1,
            shelves: 1,
            jev_live_calls: 4,
            jev_cache_hits: 6,
            jev_input_tokens: 1200,
            jev_estimated_cost_usd: 0.00005,
            avg_jev_latency_ms: 145.0,
            active_intentions: 0,
            pending_async_jobs: 0,
            completed_async_jobs: 0,
            embedded_memories: 0,
            consolidated_bridges: 0,
            entity_profiles: 0,
            duplicates_reinforced: 0,
            secrets_redacted: 0,
            secrets_blocked: 0,
            corefs_resolved: 0,
            offline_supersedes: 0,
            chunks_created: 0,
            sleep_cycles_total: 0,
            sleep_lessons_active: 0,
            sleep_insights_total: 0,
        };

        let html = render_brain_html(&vaults, &encounters, &synapses, &stats);
        assert!(html.contains("<!DOCTYPE html>"));
        assert!(html.contains("Brain &amp; Vault Explorer"));
        assert!(html.contains("<\\/script>"));
        assert!(!html.contains("Use </script> safely"));
        assert!(html.contains("$0.00005"));
    }

    #[test]
    fn renders_perspective_filters_immediate_surface_and_emergent_self_safely() {
        let vaults = vec![Vault {
            slug: "self".into(),
            title: "Self".into(),
            description: "Emergent agent identity".into(),
            shelves: vec![
                Shelf {
                    path: "self/thoughts".into(),
                    vault_slug: "self".into(),
                    slug: "thoughts".into(),
                    description: "Internal reflections".into(),
                    item_count: 1,
                },
                Shelf {
                    path: "self/bond".into(),
                    vault_slug: "self".into(),
                    slug: "bond".into(),
                    description: "Shared relational bond".into(),
                    item_count: 1,
                },
            ],
        }];
        let encounters = vec![
            RecallCard {
                id: "enc-thought-1".into(),
                text: "I notice the user prefers concise Rust answers.".into(),
                speaker: "agent".into(),
                role: "assistant".into(),
                namespace: "default".into(),
                perspective: MemoryPerspective::AgentThought,
                recorded_at: "2026-12-04T10:15:00Z".into(),
                tier: MemoryTier::Core,
                kind: MemoryKind::Fact,
                shelves: vec!["self/thoughts".into()],
                score: 2.7,
                active: true,
                superseded_by: None,
                parent_encounter_id: Some("enc-root-00".into()),
                bound_context: Some("After reviewing </script> test".into()),
                active_facets: vec!["prefers concise Rust answers".into()],
                attachments: vec![],
                anchored_dates: vec![],
                resolved_context: None,
                mention_count: 1,
            },
            RecallCard {
                id: "enc-bond-2".into(),
                text: "We collaborate well with direct technical feedback.".into(),
                speaker: "agent".into(),
                role: "assistant".into(),
                namespace: "default".into(),
                perspective: MemoryPerspective::SharedBond,
                recorded_at: "2026-12-04T10:25:00Z".into(),
                tier: MemoryTier::Standard,
                kind: MemoryKind::Relationship,
                shelves: vec!["self/bond".into()],
                score: 2.1,
                active: true,
                superseded_by: None,
                parent_encounter_id: None,
                bound_context: None,
                active_facets: vec![],
                attachments: vec![],
                anchored_dates: vec![],
                resolved_context: None,
                mention_count: 1,
            },
        ];
        let synapses = vec![];
        let stats = LibraryStats {
            total_encounters: 2,
            active_memories: 2,
            active_facets: 2,
            noise_skipped: 0,
            passing_memories: 0,
            core_memories: 1,
            vaults: 1,
            shelves: 2,
            jev_live_calls: 0,
            jev_cache_hits: 0,
            jev_input_tokens: 0,
            jev_estimated_cost_usd: 0.0,
            avg_jev_latency_ms: 0.0,
            active_intentions: 0,
            pending_async_jobs: 0,
            completed_async_jobs: 0,
            embedded_memories: 0,
            consolidated_bridges: 0,
            entity_profiles: 0,
            duplicates_reinforced: 0,
            secrets_redacted: 0,
            secrets_blocked: 0,
            corefs_resolved: 0,
            offline_supersedes: 0,
            chunks_created: 0,
            sleep_cycles_total: 0,
            sleep_lessons_active: 0,
            sleep_insights_total: 0,
        };

        let html = render_brain_html(&vaults, &encounters, &synapses, &stats);
        assert!(html.contains("Immediate Surface"));
        assert!(html.contains("Emergent Self"));
        assert!(html.contains("Zero SOUL.md"));
        assert!(html.contains("id=\"perspective-pills\""));
        assert!(html.contains("data-perspective=\"agent_thought\""));
        assert!(html.contains("data-perspective=\"agent_opinion\""));
        assert!(html.contains("data-perspective=\"shared_bond\""));
        assert!(html.contains("card.bound_context"));
        assert!(html.contains("card.active_facets"));
        assert!(html.contains("card.parent_encounter_id"));
        assert!(html.contains("After reviewing <\\/script> test"));
        assert!(!html.contains("After reviewing </script> test"));
    }
}
