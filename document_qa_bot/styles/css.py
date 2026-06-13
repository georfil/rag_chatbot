CHATBOT_CSS = """
/* ── Chat container ───────────────────────────── */
#chatbot {
    height: calc(100vh - 400px) !important;
    min-height: 400px;
    border-radius: 16px;
    border: 1px solid #f0f0f0;
    box-shadow: 0 2px 12px rgba(0,0,0,.06);
    font-family: -apple-system, system-ui, sans-serif;
}

/* ── Input row ────────────────────────────────── */
#msg-box textarea {
    border-radius: 12px;
    border: 1px solid #e5e7eb;
    padding: 12px 16px;
    font-size: 14px;
    resize: none;
    box-shadow: 0 1px 4px rgba(0,0,0,.04);
    transition: border-color .15s;
}
#msg-box textarea:focus {
    border-color: #6366f1;
    outline: none;
    box-shadow: 0 0 0 3px rgba(99,102,241,.1);
}

/* ── Clear button ─────────────────────────────── */
#clear-btn {
    border-radius: 10px;
    border: 1px solid #e5e7eb;
    background: #fff;
    color: #6b7280;
    font-size: 13px;
    transition: background .15s;
}
#clear-btn:hover { background: #f9fafb; color: #374151; }
"""


DOCUMENT_CARD_CSS = """
    <div style='display:flex;align-items:center;gap:12px;background:#fff;
                border:1px solid #ececec;border-radius:12px;padding:14px 16px;
                box-shadow:0 1px 3px rgba(0,0,0,.04);
                font-family:-apple-system,system-ui,sans-serif'>
        <div style='flex:0 0 40px;height:40px;border-radius:10px;
                    background:#f3f4f6;
                    display:flex;align-items:center;justify-content:center'>{file_icon}</div>
        <div style='flex:1;min-width:0'>
            <div style='font-weight:600;font-size:14px;color:#1a1a1a;
                        white-space:nowrap;overflow:hidden;text-overflow:ellipsis'>{file_name}</div>
            <div style='font-size:12px;color:#9ca3af;margin-top:3px'>{file_size:.2f} MB ~ {chunk_info} chunks</div>
        </div>
    </div>
    """
