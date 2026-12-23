"""Pembuat grafik Plotly untuk semua halaman."""

import numpy as np
import plotly.graph_objects as go

from .data import KELAS, SKENARIO, label
from .gaya import SUMBU, TINTA, TINTA_2, GRID, WARNA_RUTE, WARNA_SKENARIO, tata_letak


# ----------------------------------------------------------------------
# Ringkasan hasil
# ----------------------------------------------------------------------

def gap_per_kelas(df):
    """Batang berkelompok: rata-rata gap per kelas, satu warna per skenario."""
    fig = go.Figure()
    for kode in SKENARIO:
        sub = df[df["skenario"] == kode].groupby("kelas")["gap_percent"].mean().reindex(KELAS)
        fig.add_bar(
            x=KELAS, y=sub.values, name=label(kode), marker_color=WARNA_SKENARIO[kode],
            text=[f"{v:.2f}%" for v in sub.values], textposition="outside",
            textfont=dict(color=TINTA, size=12), cliponaxis=False,
            hovertemplate="%{x} · " + SKENARIO[kode]["pendek"] + "<br>Rata-rata gap %{y:.2f}%<extra></extra>",
        )
    fig.update_layout(barmode="group", bargap=0.35, bargroupgap=0.08)
    fig.update_yaxes(title="Rata-rata gap terhadap BKS (%)", rangemode="tozero")
    fig.update_xaxes(title=None, showgrid=False)
    return tata_letak(fig, tinggi=400)


def gap_per_instance(df):
    """Plot titik: gap tiap instance untuk ketiga skenario."""
    fig = go.Figure()
    urutan = list(dict.fromkeys(df["instance"]))
    for kode in SKENARIO:
        sub = df[df["skenario"] == kode].set_index("instance").reindex(urutan)
        fig.add_scatter(
            x=urutan, y=sub["gap_percent"], mode="markers", name=label(kode),
            marker=dict(size=10, color=WARNA_SKENARIO[kode], line=dict(width=2, color="white")),
            customdata=np.stack([sub["n_vehicles"], sub["total_distance"]], axis=1),
            hovertemplate="<b>%{x}</b> · " + SKENARIO[kode]["pendek"]
                          + "<br>Gap %{y:.2f}%<br>Kendaraan %{customdata[0]}"
                            "<br>Jarak %{customdata[1]:.2f}<extra></extra>",
        )
    fig.update_yaxes(title="Gap terhadap BKS (%)", rangemode="tozero")
    fig.update_xaxes(title=None, showgrid=False, tickangle=-45)
    fig.update_layout(hovermode="closest")
    return tata_letak(fig, tinggi=420)


# ----------------------------------------------------------------------
# Peta rute
# ----------------------------------------------------------------------

def peta_rute(inst, routes, sorot=None, tinggi=560, kolom_legenda=2):
    """Peta rute: satu warna per rute, panah arah tempuh, nomor pelanggan, dan
    keterangan tiap rute (jumlah pelanggan dan muatan).

    Dengan `sorot`, satu rute ditebalkan dan titiknya diberi nomor urut
    kunjungan, sedangkan rute lain menjadi abu-abu. `kolom_legenda` = jumlah
    kolom keterangan di bawah peta; 0 berarti keterangan di kanan peta."""
    fig = go.Figure()
    xy = inst.coords
    # Rute yang disorot digambar terakhir supaya tidak tertutup rute lain.
    for i in sorted(range(len(routes)), key=lambda i: i == sorot):
        route = list(routes[i])
        if not route:
            continue
        aktif = sorot is None or sorot == i
        warna = WARNA_RUTE[i % len(WARNA_RUTE)] if aktif else SUMBU
        jalur = [0] + route + [0]
        muatan = f"{sum(inst.demand[c] for c in route):.0f}/{inst.capacity:.0f}"
        jarak = sum(inst.dist[a, b] for a, b in zip(jalur[:-1], jalur[1:]))
        detail = f"{len(route)} pelanggan, muatan {muatan}, jarak {jarak:.2f}"
        grup = dict(legendgroup=f"rute{i}", legendrank=i + 1)

        fig.add_scatter(
            x=xy[jalur, 0], y=xy[jalur, 1], mode="lines", hoverinfo="skip",
            name=f"Rute {i + 1} ({len(route)} pelanggan, {muatan})",
            line=dict(color=warna, width=1.8 if sorot is None else 3.0 if aktif else 1.0,
                      dash="solid" if i < len(WARNA_RUTE) else "dash"),
            **grup,
        )
        if aktif:
            # Panah di tengah segmen; segmen sangat pendek dilewati supaya tidak menumpuk.
            awal, akhir = xy[jalur[:-1]], xy[jalur[1:]]
            geser = akhir - awal
            cukup = np.hypot(geser[:, 0], geser[:, 1]) >= 4
            tengah = ((awal + akhir) / 2)[cukup]
            fig.add_scatter(
                x=tengah[:, 0], y=tengah[:, 1], mode="markers", showlegend=False,
                marker=dict(symbol="triangle-up", size=9 if sorot is None else 12, color=warna,
                            angle=np.degrees(np.arctan2(geser[cukup, 0], geser[cukup, 1]))),
                hovertemplate=f"<b>Rute {i + 1}</b><br>" + detail.replace(", ", "<br>") + "<extra></extra>",
                **grup,
            )
        info = np.array([[c, k + 1, inst.demand[c], inst.ready_time[c], inst.due_time[c]]
                         for k, c in enumerate(route)])
        nomor = [str(c) for c in route] if sorot is None else [str(k + 1) for k in range(len(route))]
        fig.add_scatter(
            x=xy[route, 0], y=xy[route, 1], mode="markers+text" if aktif else "markers",
            text=nomor if aktif else None, textposition="top right" if sorot is None else "top center",
            textfont=dict(size=9 if sorot is None else 12, color=TINTA_2 if sorot is None else TINTA),
            marker=dict(size=8 if sorot is None else 10 if aktif else 7, color=warna),
            customdata=info, showlegend=False,
            hovertemplate="<b>Pelanggan %{customdata[0]:.0f}</b><br>"
                          f"Rute {i + 1}, kunjungan ke-%{{customdata[1]:.0f}}<br>"
                          "Permintaan %{customdata[2]:.0f}<br>"
                          "Jendela waktu [%{customdata[3]:.0f}, %{customdata[4]:.0f}]<br>"
                          f"<br><b>Rute {i + 1}</b>: {detail}<extra></extra>",
            **grup,
        )
    fig.add_scatter(
        x=[xy[0, 0]], y=[xy[0, 1]], mode="markers", name="Depot", legendrank=len(routes) + 1,
        marker=dict(symbol="square", size=16, color=TINTA, line=dict(width=2, color="white")),
        hovertemplate="<b>Depot</b><extra></extra>",
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1, title="Koordinat Y")
    fig.update_xaxes(title="Koordinat X")
    baris = -(-(len(routes) + 1) // kolom_legenda) if kolom_legenda else 0
    tata_letak(fig, tinggi=tinggi + 20 * baris)
    fig.update_layout(margin=dict(l=60, r=10, t=20, b=60))
    if kolom_legenda:
        fig.update_layout(legend=dict(orientation="h", x=0, xanchor="left", y=0, yref="container",
                                      yanchor="bottom", entrywidth=205, tracegroupgap=0, font=dict(size=11)),
                          margin_b=70 + 20 * baris)
    else:
        fig.update_layout(legend=dict(orientation="v", x=1.01, xanchor="left", y=0.5, yanchor="middle",
                                      tracegroupgap=0, font=dict(size=12)))
    return fig


# ----------------------------------------------------------------------
# Validasi jendela waktu
# ----------------------------------------------------------------------

def garis_waktu_rute(jadwal, warna, batas_depot):
    """Untuk tiap pelanggan dalam satu rute: rentang jendela waktu [ready, due]
    (abu-abu), waktu pelayanan (berwarna), dan saat kendaraan tiba (garis tegak)."""
    label_y = [f"{r.urutan}. Pelanggan {r.pelanggan}" for r in jadwal.itertuples()]
    fig = go.Figure()
    fig.add_bar(
        y=label_y, x=jadwal["due"] - jadwal["ready"], base=jadwal["ready"], orientation="h",
        name="Jendela waktu [ready, due]", marker_color=GRID, width=0.7,
        customdata=jadwal[["ready", "due"]].values,
        hovertemplate="%{y}<br>Jendela waktu [%{customdata[0]:.0f}, %{customdata[1]:.0f}]<extra></extra>",
    )
    fig.add_bar(
        y=label_y, x=jadwal["selesai"] - jadwal["mulai"], base=jadwal["mulai"], orientation="h",
        name="Pelayanan", marker_color=warna, width=0.38,
        customdata=jadwal[["mulai", "selesai", "tunggu"]].values,
        hovertemplate="%{y}<br>Dilayani %{customdata[0]:.1f} – %{customdata[1]:.1f}"
                      "<br>Menunggu %{customdata[2]:.1f}<extra></extra>",
    )
    fig.add_scatter(
        y=label_y, x=jadwal["tiba"], mode="markers", name="Tiba",
        marker=dict(symbol="line-ns", size=16, line=dict(width=2, color=TINTA)),
        hovertemplate="%{y}<br>Tiba %{x:.1f}<extra></extra>",
    )
    fig.update_layout(barmode="overlay")
    fig.update_yaxes(autorange="reversed", showgrid=False, title=None)
    fig.update_xaxes(title="Waktu", range=[0, batas_depot * 1.02])
    return tata_letak(fig, tinggi=max(260, 34 * len(jadwal) + 90))


# ----------------------------------------------------------------------
# Demo langsung
# ----------------------------------------------------------------------

def konvergensi(riwayat_per_seed, seed_terbaik, warna, kolom, judul_y, akhir_ils=None):
    """Garis konvergensi DA per iterasi. Seed pemenang berwarna, seed lain
    abu-abu. `akhir_ils` = nilai setelah tahap ILS akhir (titik tersendiri)."""
    fig = go.Figure()
    langkah = kolom == "kendaraan"
    for seed, riwayat in riwayat_per_seed.items():
        if seed == seed_terbaik:
            continue
        fig.add_scatter(
            x=riwayat["iterasi"], y=riwayat[kolom], mode="lines",
            line=dict(color=SUMBU, width=1.5, shape="hv" if langkah else "linear"),
            name="Seed lain", legendgroup="lain",
            showlegend=seed == [s for s in riwayat_per_seed if s != seed_terbaik][0],
            hovertemplate=f"Seed {seed}<br>Iterasi %{{x}}<br>{judul_y} %{{y:.2f}}<extra></extra>",
        )
    r = riwayat_per_seed[seed_terbaik]
    nama = f"Seed {seed_terbaik}" + (" (terbaik)" if len(riwayat_per_seed) > 1 else "")
    fig.add_scatter(
        x=r["iterasi"], y=r[kolom], mode="lines", name=f"DA · {nama}",
        line=dict(color=warna, width=2.5, shape="hv" if langkah else "linear"),
        hovertemplate=f"Iterasi %{{x}}<br>{judul_y} %{{y:.2f}}<extra></extra>",
    )
    if akhir_ils is not None:
        x_akhir = int(r["iterasi"].max()) + 1
        fig.add_scatter(
            x=[r["iterasi"].iloc[-1], x_akhir], y=[r[kolom].iloc[-1], akhir_ils], mode="lines",
            line=dict(color=warna, width=2, dash="dot"), showlegend=False, hoverinfo="skip",
        )
        fig.add_scatter(
            x=[x_akhir], y=[akhir_ils], mode="markers+text", name="Setelah ILS akhir",
            text=[f"Setelah ILS: {akhir_ils:.2f}" if not langkah else f"Setelah ILS: {akhir_ils:.0f}"],
            textposition="top left", textfont=dict(color=TINTA, size=12),
            marker=dict(size=11, color=warna, symbol="diamond", line=dict(width=2, color="white")),
            hovertemplate=f"Setelah ILS akhir<br>{judul_y} %{{y:.2f}}<extra></extra>",
        )
    fig.update_xaxes(title="Iterasi DA")
    fig.update_yaxes(title=judul_y, dtick=1 if langkah else None)
    fig.update_layout(hovermode="closest")
    return tata_letak(fig, tinggi=330)


def jenis_gerak(gerak, warna):
    """Batang horizontal: berapa kali tiap jenis gerak capung terjadi."""
    nama = {
        "kawanan_penuh": "Kawanan penuh (S, A, C, F, E)",
        "kawanan": "Kawanan (S, A, C)",
        "levy": "Lévy flight (tanpa tetangga)",
    }
    total = sum(gerak.values()) or 1
    kunci = ["kawanan_penuh", "kawanan", "levy"]
    nilai = [gerak.get(k, 0) for k in kunci]
    fig = go.Figure(go.Bar(
        y=[nama[k] for k in kunci], x=nilai, orientation="h", marker_color=warna, width=0.55,
        text=[f"{v:,} ({v / total:.0%})".replace(",", ".") for v in nilai], textposition="outside",
        textfont=dict(color=TINTA), cliponaxis=False,
        hovertemplate="%{y}<br>%{x} langkah<extra></extra>",
    ))
    fig.update_yaxes(autorange="reversed", showgrid=False, title=None)
    fig.update_xaxes(title="Jumlah langkah capung", range=[0, max(nilai) * 1.3 if max(nilai) else 1])
    return tata_letak(fig, tinggi=230, legenda=False)
