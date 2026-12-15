"""Pembuat grafik Plotly untuk semua halaman."""

import numpy as np
import plotly.graph_objects as go

from .data import KELAS, SKENARIO, label
from .gaya import SUMBU, TINTA, TINTA_2, GRID, WARNA_SKENARIO, tata_letak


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

def peta_rute(inst, routes, warna, sorot=None, tinggi=560):
    """Peta rute. Tanpa sorotan: semua rute digambar dengan warna skenario
    sehingga struktur dan persilangan rute terlihat. Dengan sorotan: satu rute
    tebal berwarna beserta nomor urut kunjungannya, rute lain abu-abu."""
    fig = go.Figure()
    xy = inst.coords
    for i, route in enumerate(routes):
        if not route:
            continue
        titik = [0] + list(route) + [0]
        aktif = sorot is None or sorot == i
        if sorot is None:
            w_garis, w, lebar, op = warna, warna, 1.6, 0.9
        elif aktif:
            w_garis, w, lebar, op = warna, warna, 3.0, 1.0
        else:
            w_garis, w, lebar, op = SUMBU, SUMBU, 1.0, 0.8
        fig.add_scatter(
            x=xy[titik, 0], y=xy[titik, 1], mode="lines", line=dict(color=w_garis, width=lebar),
            opacity=op, hoverinfo="skip", showlegend=False,
        )
        info = np.array([[c, i + 1, k + 1, inst.demand[c], inst.ready_time[c], inst.due_time[c]]
                         for k, c in enumerate(route)])
        fig.add_scatter(
            x=xy[route, 0], y=xy[route, 1],
            mode="markers+text" if (sorot is not None and aktif) else "markers",
            text=[str(k + 1) for k in range(len(route))] if aktif and sorot is not None else None,
            textposition="top center", textfont=dict(size=11, color=TINTA),
            marker=dict(size=9 if aktif else 7, color=w, line=dict(width=1.5, color="white")),
            customdata=info, showlegend=False,
            hovertemplate="<b>Pelanggan %{customdata[0]:.0f}</b><br>"
                          "Rute %{customdata[1]:.0f}, kunjungan ke-%{customdata[2]:.0f}<br>"
                          "Permintaan %{customdata[3]:.0f}<br>"
                          "Jendela waktu [%{customdata[4]:.0f}, %{customdata[5]:.0f}]<extra></extra>",
        )
    fig.add_scatter(
        x=[xy[0, 0]], y=[xy[0, 1]], mode="markers+text", text=["Depot"], textposition="bottom center",
        textfont=dict(color=TINTA, size=12),
        marker=dict(symbol="square", size=15, color=TINTA, line=dict(width=2, color="white")),
        hovertemplate="<b>Depot</b><extra></extra>", showlegend=False,
    )
    fig.update_yaxes(scaleanchor="x", scaleratio=1, title="Y")
    fig.update_xaxes(title="X")
    return tata_letak(fig, tinggi=tinggi, legenda=False)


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
