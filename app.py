import os
import random
import time
import glob
import cv2
import numpy as np
import pandas as pd
import streamlit as st
import torch
import gymnasium as gym
import ale_py
from gymnasium.wrappers import AtariPreprocessing, FrameStackObservation
from src.models import NatureCNN, DuelingResNet, AtariViT

gym.register_envs(ale_py)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

st.set_page_config(page_title="Atari DQL Benchmark", layout="wide")
st.title("Deep Q-Learning sur Atari (ALE/Breakout-v5)")
st.caption("Comparaison d'architectures : Nature-CNN vs Dueling-ResNet vs Atari-ViT (250 000 pas)")

MODELS = {
    "Nature-CNN (Baseline DeepMind)": (NatureCNN, "saved_models/breakout_cnn.pt"),
    "Atari-ViT (Vision Transformer)": (AtariViT, "saved_models/breakout_vit.pt"),
    "Dueling-ResNet (Double DQN)": (DuelingResNet, "saved_models/breakout_dueling_resnet.pt"),
}

ACTION_NAMES = ["NOOP (0)", "FIRE (1)", "RIGHT (2)", "LEFT (3)"]

# Barre latérale
st.sidebar.header("Paramètres de simulation")
selected_name = st.sidebar.selectbox("Architecture de l'agent :", list(MODELS.keys()))
fps_delay = st.sidebar.slider("Ralentissement (ms / frame)", 0, 80, 15)
show_attn = st.sidebar.checkbox("Superposer la carte d'attention (ViT)", value=True)
run_demo = st.sidebar.button("Lancer l'agent en direct", type="primary")

# Statut des modèles disponibles dans saved_models/
st.sidebar.divider()
st.sidebar.subheader("État des poids (.pt)")
for name, (_, path) in MODELS.items():
    status = "Prêt" if os.path.exists(path) else "Manquant"
    st.sidebar.write(f"**{name.split(' ')[0]}** : {status}")

tab_demo, tab_curves, tab_plots = st.tabs([
    "1. Démonstration en direct",
    "2. Courbes d'apprentissage (CSV)",
    "3. Figures & Cartes d'Attention (PNG)",
])

with tab_demo:
    col_screen, col_stats = st.columns([1.1, 1])
    screen_slot = col_screen.empty()
    kpi_cols = col_stats.columns(2)
    score_slot = kpi_cols[0].empty()
    step_slot = kpi_cols[1].empty()
    q_chart_slot = col_stats.empty()

    if run_demo:
        model_cls, weights_path = MODELS[selected_name]
        if not os.path.exists(weights_path):
            st.error(f"Fichier introuvable : `{weights_path}`. Dépose le fichier `.pt` depuis Colab dans `saved_models/`.")
        else:
            env = gym.make("ALE/Breakout-v5", frameskip=1, render_mode="rgb_array")
            env = AtariPreprocessing(env, frame_skip=4, screen_size=84, grayscale_obs=True)
            env = FrameStackObservation(env, stack_size=4)

            model = model_cls(env.action_space.n).to(device)
            model.load_state_dict(torch.load(weights_path, map_location=device))
            model.eval()

            state, _ = env.reset()
            done = False
            total_score = 0.0
            steps = 0

            while not done:
                with torch.no_grad():
                    s_t = torch.tensor(np.array(state)[None], dtype=torch.float32, device=device)
                    if "ViT" in selected_name and show_attn:
                        q_vals, attn = model(s_t, return_attn=True)
                    else:
                        q_vals = model(s_t)
                        attn = None

                    action = env.action_space.sample() if random.random() < 0.02 else q_vals.argmax(dim=1).item()

                state, reward, terminated, truncated, _ = env.step(action)
                total_score += reward
                steps += 1
                done = terminated or truncated

                rgb = env.unwrapped.render()

                if attn is not None:
                    attn_map = attn[0].mean(dim=0).reshape(7, 7).cpu().numpy()
                    attn_map = (attn_map - attn_map.min()) / (attn_map.max() - attn_map.min() + 1e-8)
                    heatmap = cv2.resize(np.uint8(255 * attn_map), (rgb.shape[1], rgb.shape[0]))
                    heatmap = cv2.applyColorMap(heatmap, cv2.COLORMAP_JET)
                    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
                    rgb = cv2.addWeighted(rgb, 0.65, heatmap, 0.35, 0)

                screen_slot.image(rgb, caption=f"{selected_name} | Action : {ACTION_NAMES[action]}", width=360)
                score_slot.metric("Score actuel", f"{int(total_score)} pts")
                step_slot.metric("Pas joués", f"{steps}")

                q_df = pd.DataFrame({"Q-Value": q_vals[0].cpu().numpy()}, index=ACTION_NAMES)
                q_chart_slot.bar_chart(q_df)

                if fps_delay > 0:
                    time.sleep(fps_delay / 1000.0)

            env.close()
            st.success(f"Partie terminée ! Score final réalisé par **{selected_name}** : **{int(total_score)} points**.")

with tab_curves:
    st.subheader("Progression comparative (Moyenne glissante sur 20 épisodes)")
    csv_files = {
        "Nature-CNN": "results/logs/breakout_cnn.csv",
        "Atari-ViT": "results/logs/breakout_vit.csv",
        "Dueling-ResNet": "results/logs/breakout_dueling_resnet.csv",
    }
    merged = pd.DataFrame()
    summary_rows = []

    for label, path in csv_files.items():
        if os.path.exists(path):
            df = pd.read_csv(path)
            df[label] = df["score"].rolling(20, min_periods=1).mean()
            merged = pd.concat([merged, df.set_index("step")[label]], axis=1)
            summary_rows.append({
                "Modèle": label,
                "Épisodes joués": len(df),
                "Score max atteint": int(df["score"].max()),
                "Moyenne (50 derniers ép.)": round(df["score"].tail(50).mean(), 2),
            })

    if not merged.empty:
        st.line_chart(merged.interpolate())
        st.dataframe(pd.DataFrame(summary_rows), use_container_width=True)
    else:
        st.info("Dépose tes fichiers `.csv` dans `results/logs/` pour afficher les courbes comparatives.")

with tab_plots:
    st.subheader("Visualisations haute résolution générées")
    png_files = sorted(glob.glob("results/plots/*.png"))
    if png_files:
        cols = st.columns(2)
        for idx, img_path in enumerate(png_files):
            cols[idx % 2].image(img_path, caption=os.path.basename(img_path), use_container_width=True)
    else:
        st.info("Dépose tes graphiques `.png` (courbes et carte d'attention ViT) dans `results/plots/`.")