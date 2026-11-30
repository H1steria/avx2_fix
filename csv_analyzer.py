import bisect
import os
import queue
import re
import sys
import threading
import tkinter as tk
from tkinter import filedialog, messagebox, ttk

import pandas as pd

COLS = ["HitCount", "RVA", "VA"]            # base columns; extra columns are discovered at load time
REQUIRED = ["RVA", "VA", "HitCount"]        # key columns (auto-filled when missing)
PREFERRED = ["Mnemonic", "Length", "Bytes"]  # shown first among the extra columns
EXCLUDE_OPS = ["equals", "contains", "starts with", "ends with", "regex", "<", ">", "<=", ">="]
SIDES = ("F1", "F2")
ABSENT = "-"
DESC_FIRST = {"Max_HitCount", "Delta", "HitCount_F1_num", "HitCount_F2_num"}

VIEW_MODES = [
    "All Entries", "In Both", "All in File 1", "All in File 2",
    "Only in File 1", "Only in File 2", "Hit Count Differs", "Instruction Differs",
]
TAG_COLORS = {"only": "#cfe8ff", "diff_instr": "#ffd0a8", "diff_hits": "#fff3b0", "match": "#ffb3b3"}
PAINT_COLORS = [
    ("paint_green", "Green", "#c8f7c5"),
    ("paint_yellow", "Yellow", "#fff099"),
    ("paint_blue", "Blue", "#bfe6ff"),
    ("paint_purple", "Purple", "#e2ccff"),
    ("paint_red", "Red", "#ffc2c2"),
    ("paint_orange", "Orange", "#ffd6ad"),
]
SORT_LABELS = {
    "Max_HitCount": "Max HitCount", "Delta": "Δ HitCount", "RVA_int": "RVA", "VA_int": "VA",
}


# --------------------------------------------------------------------------- helpers
def clean_arg_path(p):
    if not p:
        return ""
    p = p.strip().strip("'\"").replace("\\ ", " ")
    return os.path.abspath(os.path.expanduser(p))


def hex_to_int(val):
    try:
        return int(str(val).strip(), 16)
    except (ValueError, TypeError):
        return -1


def sort_key(side, col):
    if col == "HitCount":
        return f"HitCount_{side}_num"
    if col == "RVA":
        return "RVA_int"
    if col == "VA":
        return "VA_int"
    return f"D_{side}_{col}"


def _empty_frame():
    return pd.DataFrame({c: pd.Series(dtype=object) for c in REQUIRED})


def compute_instr_diff(m, cols):
    """True where the row is in both files and any of `cols` differs between them."""
    diff = pd.Series(False, index=m.index)
    for c in cols:
        diff |= m[f"{c}_F1"].str.upper() != m[f"{c}_F2"].str.upper()
    return (m["State"] == "both") & diff


def load_csv(path):
    """Load one CSV. Returns (DataFrame, number_of_duplicate_keys_dropped)."""
    try:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, on_bad_lines="skip",
                         engine="c", encoding="utf-8-sig")
    except Exception:
        df = pd.read_csv(path, dtype=str, keep_default_na=False, on_bad_lines="skip",
                         engine="python", encoding="utf-8-sig", encoding_errors="replace")
    df.columns = df.columns.str.strip()
    df = df.loc[:, (df.columns != "") & ~df.columns.duplicated()].copy()
    synthetic = [c for c in REQUIRED if c not in df.columns]
    for c in ("RVA", "VA"):
        if c in synthetic:  # no address column: use the row number as key
            df[c] = [f"{i:X}" for i in range(len(df))]
    if "HitCount" in synthetic:
        df["HitCount"] = "0"
    extras = [c for c in df.columns if c not in REQUIRED]
    df = df[REQUIRED + extras].copy()
    for c in ("RVA", "VA"):
        df[c] = df[c].str.strip().str.upper()
    for c in extras:
        df[c] = df[c].str.strip()
    df["HitCount"] = (pd.to_numeric(df["HitCount"].str.replace(",", "", regex=False), errors="coerce")
                      .fillna(0).astype("int64"))
    dups = int(df.duplicated(["RVA", "VA"]).sum())
    if dups:  # duplicated keys would explode the merge (many-to-many)
        df = df.drop_duplicates(["RVA", "VA"], keep="first")
    df.attrs["synthetic"] = synthetic
    return df, dups


def build_dataset(f1, f2):
    """Full outer merge of both files plus all derived columns. Returns (df, summary)."""
    df1, d1 = load_csv(f1) if f1 else (_empty_frame(), 0)
    df2, d2 = load_csv(f2) if f2 else (_empty_frame(), 0)
    synth = set(df1.attrs.get("synthetic", [])) | set(df2.attrs.get("synthetic", []))
    extras = list(dict.fromkeys(c for c in [*df1.columns, *df2.columns] if c not in REQUIRED))
    extras.sort(key=lambda c: PREFERRED.index(c) if c in PREFERRED else len(PREFERRED))
    common = [c for c in extras if c in df1.columns and c in df2.columns]
    cols = list(COLS) + extras
    value_cols = ["HitCount"] + extras

    def side_frame(df, s):
        df = df.copy()
        for c in value_cols:
            if c not in df.columns:
                df[c] = ""
        return df[["RVA", "VA"] + value_cols].rename(columns={c: f"{c}_{s}" for c in value_cols})

    m = pd.merge(side_frame(df1, "F1"), side_frame(df2, "F2"), on=["RVA", "VA"], how="outer", indicator="State")
    m["State"] = m["State"].astype(str)  # both / left_only / right_only

    for s in SIDES:
        m[f"HitCount_{s}_num"] = pd.to_numeric(m[f"HitCount_{s}"], errors="coerce").fillna(0).astype("int64")
        for c in extras:
            m[f"{c}_{s}"] = m[f"{c}_{s}"].fillna("").astype(str)

    h1, h2 = m["HitCount_F1_num"], m["HitCount_F2_num"]
    m["Max_HitCount"] = h1.where(h1 >= h2, h2)
    m["Delta"] = (h1 - h2).abs()
    m["RVA_int"] = m["RVA"].map(hex_to_int)
    m["VA_int"] = m["VA"].map(hex_to_int)

    both = m["State"] == "both"
    m["DiffHits"] = both & (h1 != h2)
    m["DiffInstr"] = compute_instr_diff(m, common)

    # Display strings (what the user sees and what Find searches)
    for s in SIDES:
        absent = m["State"] == ("right_only" if s == "F1" else "left_only")
        for c in cols:
            if c == "HitCount":
                col = m[f"HitCount_{s}_num"].astype(str)
            elif c in ("RVA", "VA"):
                col = m[c]
            else:
                col = m[f"{c}_{s}"]
            m[f"D_{s}_{c}"] = col.where(~absent, ABSENT)

    n1 = len(df1) if f1 else 0
    n2 = len(df2) if f2 else 0
    summary = (f"Total: {len(m):,} | In both: {int(both.sum()):,} | "
               f"Only F1: {int((m['State'] == 'left_only').sum()):,} | "
               f"Only F2: {int((m['State'] == 'right_only').sum()):,} | "
               f"F1 rows: {n1:,} | F2 rows: {n2:,}")
    if d1 or d2:
        summary += f" | duplicate keys dropped: F1={d1}, F2={d2}"
    if synth:
        summary += f" | auto-filled missing: {', '.join(sorted(synth))}"
    return m, summary, {"cols": cols, "common": common, "synthetic": synth}


def row_tags(state, diff_instr, diff_hits, side):
    if state == "both":
        t = "diff_instr" if diff_instr else ("diff_hits" if diff_hits else None)
    elif (state == "left_only") == (side == "F1"):
        t = "only"
    else:
        t = "absent"
    return (t,) if t else ()


class PlaceholderEntry(ttk.Entry):
    def __init__(self, master, placeholder, **kw):
        super().__init__(master, **kw)
        self.placeholder = placeholder
        self._showing = False
        self.bind("<FocusIn>", self._focus_in, add="+")
        self.bind("<FocusOut>", self._focus_out, add="+")
        self._show()

    def _show(self):
        if not ttk.Entry.get(self):
            self.insert(0, self.placeholder)
            self.configure(foreground="gray")
            self._showing = True

    def _focus_in(self, _e):
        if self._showing:
            self.delete(0, tk.END)
            self.configure(foreground="")
            self._showing = False

    def _focus_out(self, _e):
        self._show()

    def value(self):
        return "" if self._showing else ttk.Entry.get(self).strip()

    def clear(self):
        self.delete(0, tk.END)
        self._showing = False
        self.configure(foreground="")
        if self.focus_get() is not self:
            self._show()


# --------------------------------------------------------------------------- app
class SideBySideComparator:
    def __init__(self, root, file1=None, file2=None):
        self.root = root
        self.root.title("Side-by-Side Instruction Matcher")
        self.root.geometry("1500x820")
        self.root.minsize(1000, 520)

        self.df_all = pd.DataFrame()
        self.df_filtered = pd.DataFrame()
        self.cols = list(COLS)                       # all columns, in display order
        self.col_visible = {c: True for c in COLS}   # "Show"
        self.col_active = {c: True for c in COLS}    # "Use" (Find + Instruction Differs)
        self.common_cols = []                        # extra columns present in both files
        self.exclude_rules = []                      # [{col, op, value, side, enabled}]
        self.sort_column = "Max_HitCount"
        self.sort_ascending = False
        self.base_status = "Ready."

        self._search_job = None
        # Virtual dataset storage (columnar lists, no per-row Tk objects)
        self._total_rows = 0
        self._d_cols = {1: [], 2: []}
        self._states = []
        self._diff_instr = []
        self._diff_hits = []
        self._rva = []
        self._va = []
        self._matches = None

        # Virtual viewport & item pool state
        self._top = 0
        self._page_rows = 30
        self._slot_count = 31
        self._header_h = 26
        self._row_h = 20
        self._measured_geom = False
        self._pool_created = 0
        self._pool_attached = 0

        # Virtual selection state (data indices)
        self.selected_rows = set()
        self.anchor_row = None
        self.cursor_row = None

        self.manual_marks = {}
        self._loaded_pair = None
        self.tools_visible = True
        self.match_positions = []
        self.queue = queue.Queue()

        self.active_tree = None
        self.active_cell_value = ""
        self.active_col_idx = -1
        self.col_widths = {}
        self._drag_selecting = False
        self._drag_col = None
        self._suppress_sort = False

        self._build_ui()
        self.root.after(100, self._poll_queue)

        if file1 or file2:
            if file1:
                self.entry_file1.insert(0, clean_arg_path(file1))
            if file2:
                self.entry_file2.insert(0, clean_arg_path(file2))
            self.root.after(150, self.compare_files)

    # ------------------------------------------------------------------ UI
    def _build_ui(self):
        header = ttk.Frame(self.root, padding=(10, 3))
        header.pack(fill="x")
        self.btn_toggle_tools = ttk.Button(header, text="▼ Tools & Options", command=self._toggle_tools)
        self.btn_toggle_tools.pack(side="left")
        ttk.Label(header, text="Paint:").pack(side="left", padx=(12, 4))
        for tag, _label, hex_col in PAINT_COLORS:
            tk.Button(header, text="  ", bg=hex_col, activebackground=hex_col, highlightbackground=hex_col,
                      relief="raised", bd=1, command=lambda t=tag: self._paint_selected(t)).pack(side="left", padx=1)
        ttk.Button(header, text="✕", width=3, command=lambda: self._paint_selected(None)).pack(side="left", padx=(4, 2))
        ttk.Button(header, text="Clear All", command=self._clear_all_paint).pack(side="left", padx=2)
        ttk.Button(header, text="Columns…", command=self._open_columns_dialog).pack(side="left", padx=(16, 2))
        ttk.Button(header, text="Exclude rows…", command=self._open_exclude_dialog).pack(side="left", padx=2)

        self.tools_frame = ttk.Frame(self.root)
        self.tools_frame.pack(fill="x")

        top = ttk.LabelFrame(self.tools_frame, text=" Inputs & Actions ", padding=8)
        top.pack(fill="x", padx=10, pady=(4, 3))
        ttk.Label(top, text="File 1:").grid(row=0, column=0, sticky="w", padx=4)
        self.entry_file1 = ttk.Entry(top, width=45)
        self.entry_file1.grid(row=0, column=1, sticky="ew", padx=4)
        ttk.Button(top, text="Browse...", command=lambda: self._browse(self.entry_file1)).grid(row=0, column=2, padx=4)
        ttk.Label(top, text="File 2:").grid(row=1, column=0, sticky="w", padx=4, pady=4)
        self.entry_file2 = ttk.Entry(top, width=45)
        self.entry_file2.grid(row=1, column=1, sticky="ew", padx=4, pady=4)
        ttk.Button(top, text="Browse...", command=lambda: self._browse(self.entry_file2)).grid(row=1, column=2, padx=4, pady=4)
        box = ttk.Frame(top)
        box.grid(row=0, column=3, rowspan=2, padx=15)
        self.btn_compare = ttk.Button(box, text="Compare Files", command=self.compare_files)
        self.btn_compare.grid(row=0, column=0, padx=4)
        ttk.Button(box, text="Export CSV", command=self.export_csv).grid(row=0, column=1, padx=4)
        top.columnconfigure(1, weight=1)
        for e in (self.entry_file1, self.entry_file2):
            e.bind("<Return>", lambda _e: self.compare_files())

        # --- filter / sort bar
        bar = ttk.Frame(self.tools_frame, padding=(5, 3))
        bar.pack(fill="x", padx=10)
        ttk.Label(bar, text="View:").pack(side="left", padx=(5, 2))
        self.view_mode = tk.StringVar(value="All Entries")
        cb = ttk.Combobox(bar, textvariable=self.view_mode, state="readonly", width=18, values=VIEW_MODES)
        cb.pack(side="left", padx=4)
        cb.bind("<<ComboboxSelected>>", self._apply_filter_and_sort)

        ttk.Label(bar, text="Range:").pack(side="left", padx=(12, 2))
        self.entry_range = PlaceholderEntry(bar, "0x1000-0x2000", width=24)
        self.entry_range.pack(side="left", padx=2)
        self.entry_range.bind("<Return>", self._apply_filter_and_sort)
        ttk.Button(bar, text="Filter", command=self._apply_filter_and_sort).pack(side="left", padx=2)
        ttk.Button(bar, text="✕", width=3, command=self._clear_range).pack(side="left", padx=1)

        ttk.Label(bar, text="Sort:").pack(side="left", padx=(12, 2))
        for text, key in (("Max Count", "Max_HitCount"), ("F1", "HitCount_F1_num"),
                          ("F2", "HitCount_F2_num"), ("Δ", "Delta"), ("Address", "RVA_int")):
            ttk.Button(bar, text=f"▲▼ {text}", command=lambda k=key: self._sort_by(k)).pack(side="left", padx=2)
        self.lbl_sort = ttk.Label(bar, text="", font=("Segoe UI", 9, "italic"))
        self.lbl_sort.pack(side="right", padx=10)
        self._update_sort_label()

        # --- find bar
        fb = ttk.Frame(self.tools_frame, padding=(5, 3))
        fb.pack(fill="x", padx=10)
        ttk.Label(fb, text="Find:").pack(side="left", padx=(5, 2))
        self.var_find = tk.StringVar()
        self.entry_find = ttk.Entry(fb, textvariable=self.var_find, width=30)
        self.entry_find.pack(side="left", padx=2)
        self.entry_find.bind("<Return>", lambda _e: self._find_step(1))
        self.entry_find.bind("<Shift-Return>", lambda _e: self._find_step(-1))
        self.entry_find.bind("<Escape>", lambda _e: self.var_find.set(""))
        self.var_find.trace_add("write", lambda *_: self._schedule_search())

        ttk.Label(fb, text="Column:").pack(side="left", padx=(10, 2))
        self.var_find_col = tk.StringVar(value="All columns")
        c1 = ttk.Combobox(fb, textvariable=self.var_find_col, state="readonly", width=11, values=["All columns"] + COLS)
        c1.pack(side="left", padx=2)
        ttk.Label(fb, text="In:").pack(side="left", padx=(8, 2))
        self.var_find_side = tk.StringVar(value="Both files")
        c2 = ttk.Combobox(fb, textvariable=self.var_find_side, state="readonly", width=10,
                          values=["Both files", "File 1", "File 2"])
        c2.pack(side="left", padx=2)
        self.cb_find_col = c1
        for c in (c1, c2):
            c.bind("<<ComboboxSelected>>", self._apply_filter_and_sort)

        self.var_case = tk.BooleanVar(value=False)
        self.var_regex = tk.BooleanVar(value=False)
        self.var_whole = tk.BooleanVar(value=False)
        self.var_only = tk.BooleanVar(value=False)
        for text, var in (("Aa", self.var_case), ("Regex", self.var_regex),
                          ("Whole cell", self.var_whole), ("Only matching rows", self.var_only)):
            ttk.Checkbutton(fb, text=text, variable=var, command=self._apply_filter_and_sort).pack(side="left", padx=4)
        ttk.Button(fb, text="◀ Prev", width=7, command=lambda: self._find_step(-1)).pack(side="left", padx=(8, 2))
        ttk.Button(fb, text="Next ▶", width=7, command=lambda: self._find_step(1)).pack(side="left", padx=2)
        self.lbl_matches = ttk.Label(fb, text="")
        self.lbl_matches.pack(side="left", padx=8)

        # colour toggles: only "match" is on by default
        legend = ttk.Frame(self.tools_frame, padding=(5, 2))
        legend.pack(fill="x", padx=10)
        ttk.Label(legend, text="Colors:").pack(side="left", padx=(5, 2))
        self.color_vars = {}
        for tag, text, default in (("only", "only here", False), ("diff_instr", "instr differs", False),
                                   ("diff_hits", "hits differ", False), ("match", "match", True)):
            var = tk.BooleanVar(value=default)
            self.color_vars[tag] = var
            tk.Checkbutton(legend, text=text, variable=var, command=self._apply_colors,
                           bg=TAG_COLORS[tag], fg="black", activebackground=TAG_COLORS[tag],
                           selectcolor="white", font=("Segoe UI", 8)).pack(side="left", padx=2)

        # --- tables
        container = ttk.Frame(self.root)
        container.pack(fill="both", expand=True, padx=10, pady=5)
        self.table_container = container
        self.vsb = ttk.Scrollbar(container, orient="vertical", command=self._on_scrollbar_scroll)
        self.vsb.pack(side="right", fill="y")
        pane = ttk.PanedWindow(container, orient="horizontal")
        pane.pack(side="left", fill="both", expand=True)

        self.trees = {}
        for n, title in ((1, " File 1 (Left) "), (2, " File 2 (Right) ")):
            frame = ttk.LabelFrame(pane, text=title, padding=5)
            pane.add(frame, weight=1)
            tree = ttk.Treeview(frame, columns=COLS, show="headings", selectmode="extended")
            hsb = ttk.Scrollbar(frame, orient="horizontal", command=tree.xview)
            tree.configure(xscrollcommand=hsb.set)
            tree.pack(side="top", fill="both", expand=True)
            hsb.pack(side="bottom", fill="x")
            self.trees[n] = tree
        self.tree1, self.tree2 = self.trees[1], self.trees[2]
        self.active_tree = self.tree1
        self._rebuild_tree_columns()
        self._apply_colors()

        self.tree1.bind("<Configure>", self._on_tree_configure)

        for tree in (self.tree1, self.tree2):
            tree.bind("<Button-1>", lambda e, t=tree: self._on_click(e, t, "single"))
            tree.bind("<Control-Button-1>", lambda e, t=tree: self._on_click(e, t, "toggle"))
            tree.bind("<Shift-Button-1>", lambda e, t=tree: self._on_click(e, t, "range"))
            if sys.platform == "darwin":
                tree.bind("<Command-Button-1>", lambda e, t=tree: self._on_click(e, t, "toggle"))
            tree.bind("<B1-Motion>", lambda e, t=tree: self._on_drag_select(e, t))
            tree.bind("<ButtonRelease-1>", lambda e, t=tree: self._on_release(e, t))
            tree.bind("<Double-1>", lambda e, t=tree: self._on_double_click(e, t))
            tree.bind("<Button-3>", lambda e, t=tree: self._on_right_click(e, t))
            tree.bind("<Button-2>", lambda e, t=tree: self._on_right_click(e, t) if sys.platform == "darwin" else None)
            tree.bind("<Button-4>", lambda _e: self._scroll_units(-3))
            tree.bind("<Button-5>", lambda _e: self._scroll_units(3))
            tree.bind("<MouseWheel>", self._on_mousewheel)
            tree.bind("<Control-c>", self._on_ctrl_c)
            tree.bind("<Control-a>", self._select_all)
            tree.bind("<Up>", lambda _e: self._move_cursor(-1, False))
            tree.bind("<Down>", lambda _e: self._move_cursor(1, False))
            tree.bind("<Shift-Up>", lambda _e: self._move_cursor(-1, True))
            tree.bind("<Shift-Down>", lambda _e: self._move_cursor(1, True))
            tree.bind("<Prior>", lambda _e: self._move_cursor(-max(1, self._page_rows - 1), False))
            tree.bind("<Next>", lambda _e: self._move_cursor(max(1, self._page_rows - 1), False))
            tree.bind("<Shift-Prior>", lambda _e: self._move_cursor(-max(1, self._page_rows - 1), True))
            tree.bind("<Shift-Next>", lambda _e: self._move_cursor(max(1, self._page_rows - 1), True))
            tree.bind("<Home>", lambda _e: self._jump_cursor(0, False))
            tree.bind("<End>", lambda _e: self._jump_cursor(self._total_rows - 1, False))
            tree.bind("<Shift-Home>", lambda _e: self._jump_cursor(0, True))
            tree.bind("<Shift-End>", lambda _e: self._jump_cursor(self._total_rows - 1, True))

        self.root.bind("<Control-f>", self._focus_find)
        self.root.bind("<Control-t>", lambda e: self._toggle_tools())
        self.root.bind("<F3>", lambda e: self._find_step(1))
        self.root.bind("<Shift-F3>", lambda e: self._find_step(-1))

        self.context_menu = tk.Menu(self.root, tearoff=0)
        self.context_menu.add_command(label="Copy Cell", command=self._copy_cell)
        self.context_menu.add_command(label="Copy Row", command=lambda: self._copy_rows(False))
        self.context_menu.add_command(label="Copy Row (both files)", command=lambda: self._copy_rows(True))
        self.context_menu.add_separator()
        self.context_menu.add_command(label="Copy RVA", command=lambda: self._copy_column("RVA"))
        self.context_menu.add_command(label="Copy VA", command=lambda: self._copy_column("VA"))
        self.context_menu.add_separator()
        self.context_menu.add_command(label="Find this value", command=self._find_cell_value)
        self.context_menu.add_command(label="Exclude rows with this value", command=self._exclude_cell_value)

        paint_menu = tk.Menu(self.context_menu, tearoff=0)
        for tag, label, hex_col in PAINT_COLORS:
            paint_menu.add_command(label=f"  {label}", background=hex_col, foreground="black",
                                   command=lambda t=tag: self._paint_selected(t))
        paint_menu.add_separator()
        paint_menu.add_command(label="Clear Row Paint", command=lambda: self._paint_selected(None))
        paint_menu.add_command(label="Clear All Paint", command=self._clear_all_paint)
        self.context_menu.add_separator()
        self.context_menu.add_cascade(label="Paint Row(s)", menu=paint_menu)

        self.status_var = tk.StringVar(value="Ready.")
        ttk.Label(self.root, textvariable=self.status_var, relief="sunken", anchor="w", padding=4).pack(fill="x", side="bottom")

    def _toggle_tools(self):
        if self.tools_visible:
            self.tools_frame.pack_forget()
            self.tools_visible = False
            self.btn_toggle_tools.config(text="▶ Tools & Options")
        else:
            self.tools_frame.pack(fill="x", before=self.table_container)
            self.tools_visible = True
            self.btn_toggle_tools.config(text="▼ Tools & Options")

    def _apply_colors(self):
        """Show/hide each highlight colour instantly (no re-render needed)."""
        for tree in (self.tree1, self.tree2):
            for tag, var in self.color_vars.items():
                tree.tag_configure(tag, background=TAG_COLORS[tag] if var.get() else "",
                                   foreground="black" if var.get() else "")
            for tag, _label, hex_col in PAINT_COLORS:
                tree.tag_configure(tag, background=hex_col, foreground="black")
            tree.tag_configure("absent", foreground="gray")

    def _paint_selected(self, tag):
        if not self.selected_rows:
            return
        if tag:
            for i in self.selected_rows:
                self.manual_marks[(self._rva[i], self._va[i])] = tag
        elif len(self.selected_rows) == self._total_rows:
            self.manual_marks.clear()
        else:
            for i in self.selected_rows:
                self.manual_marks.pop((self._rva[i], self._va[i]), None)
        self._refresh_visible_tags()

    def _clear_all_paint(self):
        if not self.manual_marks:
            return
        self.manual_marks.clear()
        self._refresh_visible_tags()

    # ------------------------------------------------------------------ columns & exclusion
    def _visible_cols(self):
        return [c for c in self.cols if self.col_visible.get(c, True)] or list(self.cols)

    def _set_columns(self, cols, synthetic):
        old_vis, old_act = self.col_visible, self.col_active
        prev_order = [c for c in self.cols if c in cols]
        new_extras = [c for c in cols if c not in self.cols]
        self.cols = prev_order + new_extras
        self.col_visible = {c: old_vis.get(c, c not in synthetic) for c in self.cols}
        self.col_active = {c: old_act.get(c, True) for c in self.cols}
        if "HitCount" in synthetic and self.sort_column == "Max_HitCount":
            self.sort_column, self.sort_ascending = "RVA_int", True
            self._update_sort_label()
        self._rebuild_tree_columns()

    def _reorder_columns(self, new_cols):
        if list(new_cols) == self.cols:
            return
        old_cols = self.cols
        self.cols = list(new_cols)
        perm = [old_cols.index(c) for c in self.cols]
        for n in (1, 2):
            if self._d_cols[n]:
                self._d_cols[n] = [self._d_cols[n][i] for i in perm]
        self.active_col_idx = -1
        self._rebuild_tree_columns()
        self._refresh_view()

    def _rebuild_tree_columns(self):
        for n, tree in self.trees.items():
            if tree.winfo_ismapped():
                for c in tree["columns"]:
                    try:
                        w = int(tree.column(c, "width"))
                        if w > 0:
                            self.col_widths[(n, c)] = w
                    except tk.TclError:
                        pass
            for s in range(self._pool_created):
                if tree.exists(str(s)):
                    tree.delete(str(s))
            tree.configure(columns=self.cols)
            side = f"F{n}"
            for col in self.cols:
                default_w = 120 if col == "VA" else (170 if col == "Bytes" else (85 if col in COLS else 110))
                w = self.col_widths.get((n, col), default_w)
                tree.heading(col, text=col, command=lambda c=col, s=side: self._on_heading_click(sort_key(s, c)))
                tree.column(col, width=w, minwidth=40, anchor="center", stretch=False)
        self._pool_created = self._pool_attached = 0
        self._apply_display_columns()
        self.cb_find_col.configure(values=["All columns"] + self.cols)
        if self.var_find_col.get() not in ["All columns"] + self.cols:
            self.var_find_col.set("All columns")

    def _apply_display_columns(self):
        vis = self._visible_cols()
        for tree in self.trees.values():
            tree["displaycolumns"] = vis

    def _recompute_diffs(self):
        if self.df_all.empty:
            return
        use = [c for c in self.common_cols if self.col_active.get(c, True)]
        self.df_all["DiffInstr"] = compute_instr_diff(self.df_all, use)

    def _open_columns_dialog(self):
        dlg = tk.Toplevel(self.root)
        dlg.title("Columns")
        dlg.geometry("380x500")
        dlg.transient(self.root)
        ttk.Label(dlg, padding=6, justify="left",
                  text="Show = visible in the tables.\nUse = included in Find and 'Instruction Differs'.\n"
                       "Drag headers in the tables or use Up/Down to reorder.").pack(anchor="w")
        bar = ttk.Frame(dlg, padding=(6, 0))
        bar.pack(fill="x")
        tv = ttk.Treeview(dlg, columns=("show", "use"), selectmode="browse")
        tv.heading("#0", text="Column")
        tv.heading("show", text="Show")
        tv.heading("use", text="Use")
        tv.column("#0", width=210)
        tv.column("show", width=60, anchor="center")
        tv.column("use", width=60, anchor="center")
        sb = ttk.Scrollbar(dlg, orient="vertical", command=tv.yview)
        tv.configure(yscrollcommand=sb.set)
        sb.pack(side="right", fill="y", pady=6)
        tv.pack(fill="both", expand=True, padx=(6, 0), pady=6)
        mark = lambda b: "☑" if b else "☐"

        def fill():
            tv.delete(*tv.get_children())
            for c in self.cols:
                tv.insert("", "end", iid=c, text=c, values=(mark(self.col_visible[c]), mark(self.col_active[c])))

        def on_click(e):
            iid, col = tv.identify_row(e.y), tv.identify_column(e.x)
            if not iid or col not in ("#1", "#2"):
                return
            state = self.col_visible if col == "#1" else self.col_active
            state[iid] = not state[iid]
            tv.set(iid, "show" if col == "#1" else "use", mark(state[iid]))
            if col == "#1":
                self._apply_display_columns()
            else:
                self._recompute_diffs()
                self._apply_filter_and_sort()

        def set_all(state, value):
            state.update({c: value for c in self.cols})
            fill()
            self._apply_display_columns()
            self._recompute_diffs()
            self._apply_filter_and_sort()

        def move_col(delta):
            sel = tv.selection()
            if not sel:
                return
            col = sel[0]
            if col not in self.cols:
                return
            i = self.cols.index(col)
            j = i + delta
            if not (0 <= j < len(self.cols)):
                return
            new_cols = list(self.cols)
            new_cols[i], new_cols[j] = new_cols[j], new_cols[i]
            self._reorder_columns(new_cols)
            fill()
            if tv.exists(col):
                tv.selection_set(col)
                tv.see(col)

        for text, state, val in (("Show all", self.col_visible, True), ("Hide all", self.col_visible, False),
                                 ("Use all", self.col_active, True), ("Ignore all", self.col_active, False)):
            ttk.Button(bar, text=text, command=lambda s=state, v=val: set_all(s, v)).pack(side="left", padx=2)
        order_bar = ttk.Frame(dlg, padding=(6, 0, 6, 6))
        order_bar.pack(fill="x", side="bottom")
        ttk.Label(order_bar, text="Order:").pack(side="left", padx=(0, 4))
        ttk.Button(order_bar, text="▲ Move Up", command=lambda: move_col(-1)).pack(side="left", padx=2)
        ttk.Button(order_bar, text="▼ Move Down", command=lambda: move_col(1)).pack(side="left", padx=2)
        tv.bind("<Button-1>", on_click)
        fill()

    def _rule_mask(self, df, rule):
        sides = {"Both files": SIDES, "File 1": ("F1",), "File 2": ("F2",)}[rule["side"]]
        cols = self.cols if rule["col"] == "All columns" else [rule["col"]]
        op, val = rule["op"], rule["value"]
        mask = pd.Series(False, index=df.index)
        for s in sides:
            for c in cols:
                name = f"D_{s}_{c}"
                if name not in df.columns:
                    continue
                ser = df[name]
                if op == "equals":
                    hit = ser.str.lower() == val.lower()
                elif op == "contains":
                    hit = ser.str.contains(val, case=False, regex=False, na=False)
                elif op == "starts with":
                    hit = ser.str.lower().str.startswith(val.lower())
                elif op == "ends with":
                    hit = ser.str.lower().str.endswith(val.lower())
                elif op == "regex":
                    hit = ser.str.contains(val, case=False, regex=True, na=False)
                else:
                    try:
                        t = float(val)
                    except ValueError:
                        continue
                    num = pd.to_numeric(ser.str.replace(",", "", regex=False), errors="coerce")
                    hit = getattr(num, {"<": "lt", ">": "gt", "<=": "le", ">=": "ge"}[op])(t)
                mask |= hit & (ser != ABSENT)
        return mask

    def _exclude_mask(self, df):
        mask = None
        for r in self.exclude_rules:
            if r["enabled"]:
                m = self._rule_mask(df, r)
                mask = m if mask is None else (mask | m)
        return mask

    def _exclude_cell_value(self):
        if self.active_col_idx < 0 or not self.active_cell_value or self.active_cell_value == ABSENT:
            return
        side = "File 1" if self.active_tree is self.tree1 else "File 2"
        self.exclude_rules.append({"col": self.cols[self.active_col_idx], "op": "equals",
                                   "value": self.active_cell_value, "side": side, "enabled": True})
        self._apply_filter_and_sort()

    def _open_exclude_dialog(self):
        dlg = tk.Toplevel(self.root)
        dlg.title("Exclude rows")
        dlg.geometry("640x380")
        dlg.transient(self.root)
        ttk.Label(dlg, padding=6, text="A row is hidden when ANY enabled rule matches a cell in it.").pack(anchor="w")
        top = ttk.Frame(dlg, padding=6)
        top.pack(fill="x")
        v_col = tk.StringVar(value="All columns")
        v_op = tk.StringVar(value="equals")
        v_side = tk.StringVar(value="Both files")
        ttk.Combobox(top, textvariable=v_col, state="readonly", width=14,
                     values=["All columns"] + self.cols).pack(side="left", padx=2)
        ttk.Combobox(top, textvariable=v_op, state="readonly", width=11, values=EXCLUDE_OPS).pack(side="left", padx=2)
        ent = ttk.Entry(top, width=20)
        ent.pack(side="left", padx=2)
        ttk.Combobox(top, textvariable=v_side, state="readonly", width=10,
                     values=["Both files", "File 1", "File 2"]).pack(side="left", padx=2)
        lb = tk.Listbox(dlg, selectmode="extended", activestyle="none")
        lb.pack(fill="both", expand=True, padx=6, pady=4)

        def refresh():
            lb.delete(0, tk.END)
            for r in self.exclude_rules:
                lb.insert(tk.END, f"{'☑' if r['enabled'] else '☐'}  {r['col']}  {r['op']}  '{r['value']}'  ({r['side']})")

        def changed():
            refresh()
            self._apply_filter_and_sort()

        def add():
            v, op = ent.get().strip(), v_op.get()
            if v == "" and op != "equals":  # empty 'equals' = exclude blank cells
                return
            if op == "regex":
                try:
                    re.compile(v)
                except re.error as e:
                    messagebox.showerror("Regex", str(e), parent=dlg)
                    return
            elif op in ("<", ">", "<=", ">="):
                try:
                    float(v)
                except ValueError:
                    messagebox.showerror("Value", "A numeric value is required.", parent=dlg)
                    return
            self.exclude_rules.append({"col": v_col.get(), "op": op, "value": v,
                                       "side": v_side.get(), "enabled": True})
            ent.delete(0, tk.END)
            changed()

        def toggle():
            for i in lb.curselection():
                self.exclude_rules[i]["enabled"] = not self.exclude_rules[i]["enabled"]
            changed()

        def remove():
            for i in reversed(lb.curselection()):
                del self.exclude_rules[i]
            changed()

        def remove_all():
            self.exclude_rules.clear()
            changed()

        ttk.Button(top, text="Add", command=add).pack(side="left", padx=4)
        ent.bind("<Return>", lambda _e: add())
        btns = ttk.Frame(dlg, padding=6)
        btns.pack(fill="x")
        ttk.Button(btns, text="Enable / Disable", command=toggle).pack(side="left", padx=2)
        ttk.Button(btns, text="Remove", command=remove).pack(side="left", padx=2)
        ttk.Button(btns, text="Remove all", command=remove_all).pack(side="left", padx=2)
        refresh()

    # ------------------------------------------------------------------ file loading
    def _browse(self, entry):
        f = filedialog.askopenfilename(parent=self.root, filetypes=[("CSV Files", "*.csv"), ("All Files", "*.*")])
        if f:
            entry.delete(0, tk.END)
            entry.insert(0, f)

    def compare_files(self):
        f1 = clean_arg_path(self.entry_file1.get())
        f2 = clean_arg_path(self.entry_file2.get())
        f1 = f1 if self.entry_file1.get().strip() and os.path.isfile(f1) else ""
        f2 = f2 if self.entry_file2.get().strip() and os.path.isfile(f2) else ""
        if not f1 and not f2:
            messagebox.showerror("File Error", "Please provide at least one valid CSV file.", parent=self.root)
            return
        if (f1, f2) != self._loaded_pair:
            self.manual_marks.clear()
            self._loaded_pair = (f1, f2)
        self.btn_compare.config(state="disabled")
        self.status_var.set("[*] Processing files in background...")
        threading.Thread(target=self._worker, args=(f1, f2), daemon=True).start()

    def _worker(self, f1, f2):
        try:
            self.queue.put(("ok",) + build_dataset(f1, f2))
        except Exception as e:  # reported on the UI thread
            self.queue.put(("err", str(e)))

    def _poll_queue(self):
        try:
            while True:
                msg = self.queue.get_nowait()
                self.btn_compare.config(state="normal")
                if msg[0] == "ok":
                    self.df_all, self.base_status, meta = msg[1], msg[2], msg[3]
                    self.common_cols = meta["common"]
                    self._set_columns(meta["cols"], meta["synthetic"])
                    self._recompute_diffs()
                    self._apply_filter_and_sort()
                else:
                    self.status_var.set("[-] Error processing files.")
                    messagebox.showerror("Processing Error", msg[1], parent=self.root)
        except queue.Empty:
            pass
        self.root.after(100, self._poll_queue)

    # ------------------------------------------------------------------ filtering / sorting / searching
    def _parse_range(self):
        raw = self.entry_range.value()
        if not raw:
            return None, ""
        parts = [p.strip() for p in raw.replace("..", "-").replace(":", "-").split("-") if p.strip()]
        try:
            if len(parts) == 1:
                v = int(parts[0], 16)
                return (v, v), ""
            if len(parts) == 2:
                a, b = int(parts[0], 16), int(parts[1], 16)
                return (min(a, b), max(a, b)), ""
        except ValueError:
            pass
        return None, "Invalid range (use hex, e.g. 0x1000-0x2000)"

    def _clear_range(self):
        self.entry_range.clear()
        self._apply_filter_and_sort()

    def _search_mask(self, df, query):
        """Boolean mask of rows matching the Find query, or (None, error)."""
        sides = {"Both files": SIDES, "File 1": ("F1",), "File 2": ("F2",)}[self.var_find_side.get()]
        col_sel = self.var_find_col.get()
        cols = ([c for c in self.cols if self.col_active.get(c, True)]
                if col_sel == "All columns" else [col_sel])
        case, use_re, whole = self.var_case.get(), self.var_regex.get(), self.var_whole.get()
        mask = pd.Series(False, index=df.index)
        try:
            if use_re:
                re.compile(query)
            for s in sides:
                for c in cols:
                    if f"D_{s}_{c}" not in df.columns:
                        continue
                    ser = df[f"D_{s}_{c}"]
                    if whole and not use_re:
                        hit = (ser == query) if case else (ser.str.lower() == query.lower())
                    elif whole:
                        hit = ser.str.fullmatch(query, case=case, na=False)
                    else:
                        hit = ser.str.contains(query, case=case, regex=use_re, na=False)
                    mask |= hit & (ser != ABSENT)
        except re.error as e:
            return None, f"Invalid regex: {e}"
        return mask, ""

    def _schedule_search(self):
        if self._search_job:
            self.root.after_cancel(self._search_job)
        self._search_job = self.root.after(250, self._apply_filter_and_sort)

    def _apply_filter_and_sort(self, *_):
        if self._search_job:
            self.root.after_cancel(self._search_job)
            self._search_job = None
        if self.df_all.empty:
            return
        df, state = self.df_all, self.df_all["State"]
        mode = self.view_mode.get()
        if mode == "In Both":
            df = df[state == "both"]
        elif mode == "All in File 1":
            df = df[state.isin(["both", "left_only"])]
        elif mode == "All in File 2":
            df = df[state.isin(["both", "right_only"])]
        elif mode == "Only in File 1":
            df = df[state == "left_only"]
        elif mode == "Only in File 2":
            df = df[state == "right_only"]
        elif mode == "Hit Count Differs":
            df = df[df["DiffHits"]]
        elif mode == "Instruction Differs":
            df = df[df["DiffInstr"]]

        notes = []
        bounds, err = self._parse_range()
        if err:
            notes.append(err)
        if bounds:
            lo, hi = bounds
            df = df[df["RVA_int"].between(lo, hi) | df["VA_int"].between(lo, hi)]
            notes.append(f"range {hex(lo)}-{hex(hi)}")

        excl = self._exclude_mask(df)
        if excl is not None:
            notes.append(f"{int(excl.sum()):,} excluded by rules")
            df = df[~excl]

        key = self.sort_column
        if key in df.columns:
            if key.startswith("D_"):  # any column: numeric sort if mostly numbers, else text
                ser = df[key]
                num = pd.to_numeric(ser.str.replace(",", "", regex=False), errors="coerce")
                sk = num if num.notna().sum() * 2 > (ser != ABSENT).sum() else ser.str.lower()
                df = (df.assign(_sk=sk)
                        .sort_values(by=["_sk", "RVA_int"], ascending=[self.sort_ascending, True])
                        .drop(columns="_sk"))
            elif key == "RVA_int":
                df = df.sort_values(by=key, ascending=self.sort_ascending, kind="mergesort")
            else:
                df = df.sort_values(by=[key, "RVA_int"], ascending=[self.sort_ascending, True])

        query = self.var_find.get()
        match_list = None
        search_err = ""
        if query:
            mask, search_err = self._search_mask(df, query)
            if mask is not None:
                if self.var_only.get():
                    df = df[mask]
                    match_list = [True] * len(df)
                else:
                    match_list = mask.tolist()
        self.match_positions = [i for i, v in enumerate(match_list) if v] if match_list else []
        self.lbl_matches.config(
            text=search_err if search_err else (f"{len(self.match_positions):,} match(es)" if query else ""))

        self.df_filtered = df
        self._render(df, match_list)
        notes.insert(0, f"Showing {len(df):,} of {len(self.df_all):,} rows")
        self.status_var.set(self.base_status + "   ||   " + " | ".join(notes))

    def _update_sort_label(self):
        k = self.sort_column
        if k in SORT_LABELS:
            name = SORT_LABELS[k]
        elif k.startswith("D_"):
            _, side, col = k.split("_", 2)
            name = f"{col} ({side})"
        else:
            name = k
        self.lbl_sort.config(text=f"Sorted by: {name} ({'ASC' if self.sort_ascending else 'DESC'})")

    def _sort_by(self, column_name):
        if self.df_all.empty:
            return
        if self.sort_column == column_name:
            self.sort_ascending = not self.sort_ascending
        else:
            self.sort_column = column_name
            self.sort_ascending = column_name not in DESC_FIRST
        self._update_sort_label()
        self._apply_filter_and_sort()

    # ------------------------------------------------------------------ virtual rendering
    def _render(self, df, match_list):
        self._total_rows = len(df)
        self._top = 0
        self.selected_rows.clear()
        self.anchor_row = None
        self.cursor_row = None

        if df.empty:
            self._d_cols = {1: [], 2: []}
            self._states = []
            self._diff_instr = []
            self._diff_hits = []
            self._rva = []
            self._va = []
            self._matches = None
        else:
            for n, s in ((1, "F1"), (2, "F2")):
                self._d_cols[n] = [df[f"D_{s}_{c}"].tolist() for c in self.cols]
            self._states = df["State"].tolist()
            self._diff_instr = df["DiffInstr"].tolist()
            self._diff_hits = df["DiffHits"].tolist()
            self._rva = df["RVA"].tolist()
            self._va = df["VA"].tolist()
            self._matches = match_list

        self._refresh_view()

    def _row_values(self, n, idx):
        return tuple(col[idx] for col in self._d_cols[n])

    def _row_tags(self, idx):
        paint = self.manual_marks.get((self._rva[idx], self._va[idx]))
        if paint:
            t = (paint,)
            return t, t
        if self._matches is not None and self._matches[idx]:
            return ("match",), ("match",)
        st = self._states[idx]
        di = self._diff_instr[idx]
        dh = self._diff_hits[idx]
        return row_tags(st, di, dh, "F1"), row_tags(st, di, dh, "F2")

    def _refresh_view(self):
        self._clamp_top()
        need = min(self._slot_count, max(0, self._total_rows - self._top))

        # Resize attached virtual item pool to `need`
        if need > self._pool_created:
            for s in range(self._pool_created, need):
                iid = str(s)
                self.tree1.insert("", "end", iid=iid, values=())
                self.tree2.insert("", "end", iid=iid, values=())
            self._pool_created = need
            self._pool_attached = need
        elif need > self._pool_attached:
            for s in range(self._pool_attached, need):
                iid = str(s)
                self.tree1.reattach(iid, "", "end")
                self.tree2.reattach(iid, "", "end")
            self._pool_attached = need
        elif need < self._pool_attached:
            for s in range(need, self._pool_attached):
                iid = str(s)
                self.tree1.detach(iid)
                self.tree2.detach(iid)
            self._pool_attached = need

        for s in range(need):
            idx = self._top + s
            iid = str(s)
            t1, t2 = self._row_tags(idx)
            self.tree1.item(iid, values=self._row_values(1, idx), tags=t1)
            self.tree2.item(iid, values=self._row_values(2, idx), tags=t2)

        self.tree1.yview_moveto(0.0)
        self.tree2.yview_moveto(0.0)
        self._sync_tree_selection()
        self._update_scrollbar()

        if need > 0 and not self._measured_geom:
            self.root.after_idle(self._measure_geom)

    def _refresh_visible_tags(self):
        for s in range(self._pool_attached):
            idx = self._top + s
            iid = str(s)
            t1, t2 = self._row_tags(idx)
            self.tree1.item(iid, tags=t1)
            self.tree2.item(iid, tags=t2)

    def _sync_tree_selection(self):
        vis_sel = [
            str(s) for s in range(self._pool_attached)
            if (self._top + s) in self.selected_rows
        ]
        self.tree1.selection_set(vis_sel)
        self.tree2.selection_set(vis_sel)

    def _update_scrollbar(self):
        if self._total_rows <= 0:
            self.vsb.set(0.0, 1.0)
            return
        first = self._top / self._total_rows
        last = min(1.0, (self._top + self._page_rows) / self._total_rows)
        self.vsb.set(first, last)

    def _clamp_top(self):
        max_top = max(0, self._total_rows - self._page_rows)
        if self._top < 0:
            self._top = 0
        elif self._top > max_top:
            self._top = max_top

    def _measure_geom(self):
        if self._pool_attached <= 0:
            return
        bb = self.tree1.bbox("0")
        if not bb:
            return
        self._header_h = max(1, bb[1])
        self._row_h = max(1, bb[3])
        self._measured_geom = True
        self._on_tree_configure()

    def _on_tree_configure(self, _e=None):
        h = self.tree1.winfo_height()
        if h <= 1:
            return
        usable = max(self._row_h, h - self._header_h)
        new_page = max(1, usable // self._row_h)
        new_slots = max(1, (usable + self._row_h - 1) // self._row_h)
        if new_page != self._page_rows or new_slots != self._slot_count:
            self._page_rows = new_page
            self._slot_count = new_slots
            self._refresh_view()

    # ------------------------------------------------------------------ find navigation
    def _focus_find(self, _e=None):
        if not self.tools_visible:
            self._toggle_tools()
        self.entry_find.focus_set()
        self.entry_find.select_range(0, tk.END)
        return "break"

    def _find_step(self, direction):
        if not self.var_find.get():
            self._focus_find()
            return "break"
        pos = self.match_positions
        if not pos:
            return "break"
        if self.cursor_row is not None:
            cur = self.cursor_row
        elif self.selected_rows:
            cur = min(self.selected_rows) if direction > 0 else max(self.selected_rows)
        else:
            cur = -1 if direction > 0 else self._total_rows
        if direction > 0:
            k = bisect.bisect_right(pos, cur)
            k = k if k < len(pos) else 0
        else:
            k = bisect.bisect_left(pos, cur) - 1
            k = k if k >= 0 else len(pos) - 1
        self._goto_row(pos[k])
        self.lbl_matches.config(text=f"{k + 1:,} / {len(pos):,}")
        return "break"

    def _goto_row(self, idx):
        if not (0 <= idx < self._total_rows):
            return
        self.selected_rows = {idx}
        self.anchor_row = idx
        self.cursor_row = idx
        self._ensure_visible(idx)
        self._refresh_view()

    def _ensure_visible(self, idx):
        if idx < self._top:
            self._top = idx
        elif idx >= self._top + self._page_rows:
            self._top = idx - self._page_rows + 1
        self._clamp_top()

    def _find_cell_value(self):
        if self.active_cell_value and self.active_cell_value != ABSENT:
            self.var_find_col.set("All columns")
            self.var_whole.set(True)
            self.var_find.set(self.active_cell_value)
            self._apply_filter_and_sort()

    # ------------------------------------------------------------------ selection / scrolling
    def _on_heading_click(self, column_name):
        if self._suppress_sort:
            self._suppress_sort = False
            return
        self._sort_by(column_name)

    def _on_click(self, event, tree, mode):
        region = tree.identify_region(event.x, event.y)
        if region == "separator":
            self._drag_selecting = False
            self._drag_col = None
            return None  # let Tk handle column resizing
        if region == "heading":
            self._drag_selecting = False
            self._drag_col = None
            if mode == "single":
                col_id = tree.identify_column(event.x)
                vis = self._visible_cols()
                if col_id:
                    cidx = int(col_id.lstrip("#")) - 1
                    if 0 <= cidx < len(vis):
                        self._drag_col = [tree, vis[cidx], event.x, False]
            return None  # let Tk handle column sorting
        tree.focus_set()
        self.active_tree = tree
        self._drag_col = None
        if region != "cell":
            self._drag_selecting = False
            return "break"
        row_id = tree.identify_row(event.y)
        if not row_id:
            self._drag_selecting = False
            return "break"
        idx = self._top + int(row_id)
        if not (0 <= idx < self._total_rows):
            self._drag_selecting = False
            return "break"
        self._update_active_cell(tree, idx, event.x)
        self._drag_selecting = True

        if mode == "single":
            self.selected_rows = {idx}
            self.anchor_row = idx
        elif mode == "toggle":
            if idx in self.selected_rows:
                self.selected_rows.remove(idx)
            else:
                self.selected_rows.add(idx)
            self.anchor_row = idx
        elif mode == "range":
            anchor = self.anchor_row if self.anchor_row is not None else idx
            lo, hi = min(anchor, idx), max(anchor, idx)
            self.selected_rows = set(range(lo, hi + 1))
        self.cursor_row = idx
        self._sync_tree_selection()
        return "break"

    def _on_drag_select(self, event, tree):
        if self._drag_col is not None and self._drag_col[0] is tree:
            if abs(event.x - self._drag_col[2]) > 6:
                self._drag_col[3] = True
                tree.configure(cursor="sb_h_double_arrow")
            return
        if not self._drag_selecting or self.anchor_row is None or tree.identify_region(event.x, event.y) != "cell":
            return
        row_id = tree.identify_row(event.y)
        if not row_id:
            return
        idx = self._top + int(row_id)
        if 0 <= idx < self._total_rows and idx != self.cursor_row:
            lo, hi = min(self.anchor_row, idx), max(self.anchor_row, idx)
            self.selected_rows = set(range(lo, hi + 1))
            self.cursor_row = idx
            self._sync_tree_selection()

    def _on_release(self, event, tree):
        self._drag_selecting = False
        if self._drag_col is None:
            return None
        drag_tree, src_col, _start_x, moved = self._drag_col
        self._drag_col = None
        drag_tree.configure(cursor="")
        if moved and drag_tree is tree:
            self._suppress_sort = True
            self.root.after_idle(lambda: setattr(self, "_suppress_sort", False))
            vis = self._visible_cols()
            if vis:
                target_id = tree.identify_column(event.x)
                if target_id:
                    tidx = int(target_id.lstrip("#")) - 1
                elif event.x <= 0:
                    tidx = 0
                else:
                    tidx = len(vis) - 1
                tidx = max(0, min(len(vis) - 1, tidx))
                dst_col = vis[tidx]
                if src_col != dst_col:
                    old_src = self.cols.index(src_col)
                    old_dst = self.cols.index(dst_col)
                    new_cols = list(self.cols)
                    new_cols.pop(old_src)
                    insert_at = new_cols.index(dst_col) + (1 if old_src < old_dst else 0)
                    new_cols.insert(insert_at, src_col)
                    self.root.after_idle(self._reorder_columns, new_cols)
        return None

    def _select_all(self, _e=None):
        if self._total_rows:
            self.selected_rows = set(range(self._total_rows))
            self._sync_tree_selection()
        return "break"

    def _move_cursor(self, delta, extend):
        if self._total_rows <= 0:
            return "break"
        cur = self.cursor_row if self.cursor_row is not None else self._top
        return self._jump_cursor(cur + delta, extend)

    def _jump_cursor(self, target, extend):
        if self._total_rows <= 0:
            return "break"
        idx = max(0, min(self._total_rows - 1, target))
        if extend:
            anchor = self.anchor_row if self.anchor_row is not None else idx
            lo, hi = min(anchor, idx), max(anchor, idx)
            self.selected_rows = set(range(lo, hi + 1))
        else:
            self.selected_rows = {idx}
            self.anchor_row = idx
        self.cursor_row = idx
        self._ensure_visible(idx)
        self._refresh_view()
        return "break"

    def _scroll_units(self, n):
        if self._total_rows <= 0:
            return "break"
        old_top = self._top
        self._top += n
        self._clamp_top()
        if self._top != old_top:
            self._refresh_view()
        return "break"

    def _on_scrollbar_scroll(self, action, *args):
        if self._total_rows <= 0:
            return
        old_top = self._top
        if action == "moveto":
            frac = float(args[0])
            self._top = int(round(frac * self._total_rows))
        elif action == "scroll":
            count = int(args[0])
            what = args[1]
            step = 1 if what == "units" else max(1, self._page_rows - 1)
            self._top += count * step
        self._clamp_top()
        if self._top != old_top:
            self._refresh_view()

    def _on_mousewheel(self, event):
        if sys.platform == "darwin":
            units = -event.delta
        else:
            units = (-int(event.delta / 120) or (-1 if event.delta > 0 else 1)) * 3
        return self._scroll_units(units)

    # ------------------------------------------------------------------ clipboard
    def _tree_no(self, tree):
        return 1 if tree is self.tree1 else 2

    def _selected_indices(self):
        return sorted(self.selected_rows)

    def _update_active_cell(self, tree, idx, x):
        col_id = tree.identify_column(x)
        if col_id:
            col_idx = int(col_id.lstrip("#")) - 1
            vis = self._visible_cols()  # "#n" is the position among the *displayed* columns
            if 0 <= idx < self._total_rows and 0 <= col_idx < len(vis):
                self.active_col_idx = self.cols.index(vis[col_idx])
                self.active_cell_value = str(self._d_cols[self._tree_no(tree)][self.active_col_idx][idx])

    def _on_double_click(self, event, tree):
        if tree.identify_region(event.x, event.y) != "cell":
            return
        row_id = tree.identify_row(event.y)
        if row_id:
            self.active_tree = tree
            self._update_active_cell(tree, self._top + int(row_id), event.x)
            self._copy_cell()

    def _on_right_click(self, event, tree):
        if tree.identify_region(event.x, event.y) != "cell":
            return
        row_id = tree.identify_row(event.y)
        if not row_id:
            return
        idx = self._top + int(row_id)
        if not (0 <= idx < self._total_rows):
            return
        self.active_tree = tree
        if idx not in self.selected_rows:
            self.selected_rows = {idx}
            self.anchor_row = idx
            self.cursor_row = idx
            self._sync_tree_selection()
        self._update_active_cell(tree, idx, event.x)
        cnt = len(self.selected_rows)
        short = self.active_cell_value if len(self.active_cell_value) <= 20 else self.active_cell_value[:20] + ".."
        self.context_menu.entryconfigure(0, label=f"Copy Cell: '{short}'")
        self.context_menu.entryconfigure(1, label=f"Copy {cnt} Rows" if cnt > 1 else "Copy Row")
        self.context_menu.entryconfigure(2, label=f"Copy {cnt} Rows (both files)" if cnt > 1 else "Copy Row (both files)")
        self.context_menu.tk_popup(event.x_root, event.y_root)

    def _on_ctrl_c(self, _e=None):
        if len(self.selected_rows) > 1 or not self.active_cell_value or self.active_cell_value == ABSENT:
            self._copy_rows(False)
        else:
            self._copy_cell()
        return "break"

    def _copy_cell(self):
        if self.active_cell_value and self.active_cell_value != ABSENT:
            self._to_clipboard(self.active_cell_value)

    def _copy_rows(self, both):
        idxs = self._selected_indices()
        if not idxs:
            return
        n = self._tree_no(self.active_tree)
        lines = []
        for i in idxs:
            if both:
                vals = self._row_values(1, i) + self._row_values(2, i)
            else:
                vals = self._row_values(n, i)
            lines.append("\t".join(map(str, vals)))
        self._to_clipboard("\n".join(lines), f"{len(lines)} row(s)")

    def _copy_column(self, col):
        if col not in self.cols:
            return
        idx = self.cols.index(col)
        col_data = self._d_cols[self._tree_no(self.active_tree)][idx]
        vals = [col_data[i] for i in self._selected_indices() if col_data[i] != ABSENT]
        if vals:
            self._to_clipboard("\n".join(vals), f"{len(vals)} {col}")

    def _to_clipboard(self, text, label=None):
        self.root.clipboard_clear()
        self.root.clipboard_append(text)
        shown = label or (text if len(text) <= 40 else text[:40] + "…")
        prev = self.status_var.get()
        self.status_var.set(f"Copied: {shown}")
        self.root.after(1500, lambda: self.status_var.set(prev) if self.status_var.get().startswith("Copied") else None)

    # ------------------------------------------------------------------ export
    def export_csv(self):
        if self.df_filtered.empty:
            messagebox.showinfo("Export", "No data to export.", parent=self.root)
            return
        path = filedialog.asksaveasfilename(parent=self.root, defaultextension=".csv",
                                            filetypes=[("CSV files", "*.csv")])
        if not path:
            return
        df = self.df_filtered
        out = pd.DataFrame({"RVA": df["RVA"], "VA": df["VA"], "State": df["State"]})
        for s in SIDES:
            for c in self._visible_cols():
                if c in ("RVA", "VA"):
                    continue
                out[f"{s}_{c}"] = df[f"D_{s}_{c}"].where(df[f"D_{s}_{c}"] != ABSENT, "")
        out["Delta"] = df["Delta"]
        try:
            out.to_csv(path, index=False)
            messagebox.showinfo("Export", f"Saved {len(out):,} rows to:\n{path}", parent=self.root)
        except OSError as e:
            messagebox.showerror("Export", str(e), parent=self.root)


if __name__ == "__main__":
    a1 = sys.argv[1] if len(sys.argv) > 1 else None
    a2 = sys.argv[2] if len(sys.argv) > 2 else None
    tk_root = tk.Tk()
    SideBySideComparator(tk_root, a1, a2)
    tk_root.mainloop()