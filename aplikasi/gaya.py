"""Warna dan gaya grafik yang dipakai di seluruh halaman.

Setiap skenario punya SATU warna tetap di semua halaman, supaya penguji
yang sudah mengenali "biru = DA murni" tidak tertukar saat pindah halaman.
"""

FONT = 'system-ui, -apple-system, "Segoe UI", sans-serif'

TINTA = "#191919"          # teks utama
TINTA_2 = "#666666"        # teks sekunder (sumbu, legenda)
GRID = "#e7e7e7"           # garis bantu
SUMBU = "#c2c2c2"          # garis sumbu / rute yang tidak disorot
PERMUKAAN = "#ffffff"

# Warna per skenario (tiga slot pertama palet kategorikal yang lolos uji
# buta warna untuk semua pasangan).
WARNA_SKENARIO = {
    "S1": "#257de0",   # biru   - DA murni
    "S2": "#f47230",   # oranye - DA-ILS inkremen 2
    "S3": "#00b894",   # tosca  - DA-ILS akhir
}

# Warna per rute di peta rute. Sepuluh warna pertama paling mudah dibedakan,
# jadi kelas C1 dan C2 (paling banyak 10 rute) hanya memakai bagian itu.
WARNA_RUTE = [
    "#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd",
    "#8c564b", "#e377c2", "#17becf", "#bcbd22", "#1b3a6b",
    "#f2b701", "#00664b", "#8b0a50", "#6ec6ff", "#a6d854",
    "#ff9da7", "#5b3fd6", "#c08552", "#00a58e", "#e6007e",
]

BAIK = "#0aac23"
KRITIS = "#dc3c3d"


def titik(warna):
    """Bulatan kecil berwarna skenario, untuk diletakkan sebelum nama skenario."""
    return f'<span class="titik" style="background:{warna}"></span>'


def tata_letak(fig, tinggi=420, judul=None, legenda=True):
    """Gaya dasar Plotly: latar putih, grid tipis, teks abu-abu."""
    if judul:
        fig.update_layout(title=dict(text=judul, font=dict(size=15, color=TINTA), x=0, xanchor="left"))
    fig.update_layout(
        height=tinggi,
        font=dict(family=FONT, size=13, color=TINTA),
        paper_bgcolor=PERMUKAAN,
        plot_bgcolor=PERMUKAAN,
        margin=dict(l=70, r=20, t=(80 if judul else 50) if legenda else (50 if judul else 20), b=60),
        showlegend=legenda,
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0,
                    font=dict(color=TINTA_2)),
        hoverlabel=dict(bgcolor="white", bordercolor=SUMBU, font=dict(family=FONT, color=TINTA)),
    )
    sumbu = dict(gridcolor=GRID, linecolor=SUMBU, zeroline=False, showline=True, automargin=True,
                 tickfont=dict(color=TINTA_2), title_font=dict(color=TINTA_2))
    fig.update_xaxes(**sumbu)
    fig.update_yaxes(**sumbu)
    return fig


CSS = """
<style>
.block-container {padding-top: 2rem; max-width: 1400px;}
div[data-testid="stMetricValue"] {font-size: 1.6rem;}
.baris-kartu {display: grid; grid-template-columns: repeat(auto-fit, minmax(270px, 1fr)); gap: 1.25rem;}
.kartu-skenario {border: 1px solid #e7e7e7; border-radius: 10px; padding: 1.25rem 1.4rem; color: #191919;}
.kartu-nomor {font-size: 0.9rem; color: #666666;}
.kartu-nama {font-size: 1.2rem; font-weight: 600; line-height: 1.4;}
.kartu-gap {font-size: 2.6rem; font-weight: 600; line-height: 1.1; margin-top: 1rem;}
.kartu-ket {font-size: 0.9rem; color: #666666; margin-top: 0.2rem;}
.kartu-skenario dl.kartu-rinci {margin: 1.1rem 0; padding: 0;}
.kartu-rinci > div {display: flex; justify-content: space-between; align-items: baseline;
                    padding: 0.45rem 0; border-top: 1px solid #e7e7e7;}
.kartu-rinci > div:last-child {border-bottom: 1px solid #e7e7e7;}
.kartu-skenario .kartu-rinci dt {margin: 0; font-size: 0.95rem; font-weight: 400; color: #666666;}
.kartu-skenario .kartu-rinci dd {margin: 0; font-size: 1.05rem; font-weight: 600; font-variant-numeric: tabular-nums;}
.kartu-uraian {font-size: 0.92rem; line-height: 1.55; color: #666666;}
.utuh {white-space: nowrap;}
.titik {display:inline-block; width:10px; height:10px; border-radius:50%; margin-right:6px;}
</style>
"""
