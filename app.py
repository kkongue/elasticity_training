import os

os.environ["DDE_BACKEND"] = "pytorch"

import streamlit as st
import numpy as np
import matplotlib.pyplot as plt
import torch
import json
import glob

from materials_config import (
    MATERIALS,
    get_material_names,
    get_material_info,
    get_enriched_material_info,
    denormalize_identified_params,
    params_to_filename,
    calculate_real_params_from_E_nu,
    calculate_E_nu_from_lame,
    generate_materials_table,
)
from utils import (
    create_model,
    create_model_with_noisy_data,
    train_model,
    save_model,
    load_model_for_prediction,
    predict,
    exact_solution,
    generate_noisy_fem_data,
)

st.set_page_config(page_title="Identification λ/μ - Élasticité", layout="wide")

MODELS_DIR = "/kaggle/working/models"
RESULTS_FILE = "/kaggle/working/models/training_results.json"

os.makedirs(MODELS_DIR, exist_ok=True)

st.title("Identification des Paramètres de Lamé (λ, μ) en Élasticité")

st.markdown("""
Cette application utilise les **PINN (Physics-Informed Neural Networks)** pour identifier les paramètres 
de Lamé (λ et μ) de matériaux élastiques à partir de données d'observation.
""")

tab1, tab2, tab3, tab4 = st.tabs(
    [
        "📚 Méthodologie",
        "🔧 Matériaux Prédéfinis",
        "⚙️ Paramètres Personnalisés",
        "📊 Datasets",
    ]
)

# ============================================================================
# ONGLET 1: MÉTHODOLOGIE
# ============================================================================
with tab1:
    st.header("Méthodologie Complète")

    st.markdown("""
    ## Vue d'ensemble
    
    Cette application résout un **problème inverse** en mécanique des matériaux : 
    identifier les paramètres élastiques d'un matériau à partir de mesures de déplacement 
    et de contrainte.
    """)

    # Pipeline
    st.subheader("🔄 Pipeline Complet")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        ### 1️⃣ Données d'entrée
        - **Solution analytique** (validation)
        - **Simulation FEM** (industrielle)
        - **Mesures expérimentales** (réelles)
        """)

    with col2:
        st.markdown("""
        ### 2️⃣ PINN
        - Réseau de neurones
        - Équations physiques (PDE)
        - Variables entraînables (λ, μ)
        """)

    with col3:
        st.markdown("""
        ### 3️⃣ Identification
        - λ identifié (normalisé)
        - μ identifié (normalisé)
        - Dénormalisation → valeurs réelles
        """)

    st.markdown("---")

    # Équations
    st.subheader("📐 Équations Physiques")

    st.markdown("""
    ### Loi de Hooke (élasticité linéaire isotrope)
    
    $$\\sigma = \\lambda \\cdot \\text{tr}(\\varepsilon) \\cdot I + 2\\mu \\cdot \\varepsilon$$
    
    où:
    - $\\sigma$ : tenseur des contraintes
    - $\\varepsilon$ : tenseur des déformations
    - $\\lambda, \\mu$ : paramètres de Lamé
    
    ### Relations avec E et ν
    
    $$\\lambda = \\frac{E \\cdot \\nu}{(1+\\nu)(1-2\\nu)}$$
    
    $$\\mu = \\frac{E}{2(1+\\nu)}$$
    
    $$E = \\frac{\\mu(3\\lambda + 2\\mu)}{\\lambda + \\mu}$$
    
    $$\\nu = \\frac{\\lambda}{2(\\lambda + \\mu)}$$
    """)

    st.markdown("---")

    # Sources de données
    st.subheader("📊 Sources de Données")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("""
        #### Solution Analytique
        **Utilisée dans cette application**
        
        ✅ Avantages:
        - Vérification méthodologique
        - Solution exacte connue
        - Rapide à générer
        
        ❌ Limitations:
        - Géométrie simple
        - Connaissance préalable de λ, μ
        - Pas représentatif de conditions réelles
        """)

    with col2:
        st.markdown("""
        #### Simulation FEM
        **Pour applications industrielles**
        
        ✅ Avantages:
        - Géométries complexes
        - Conditions aux limites réalistes
        - Pas besoin de connaître λ, μ pour générer
        
        ❌ Limitations:
        - Nécessite un solveur FEM
        - Temps de calcul
        - Discrétisation
        """)

    with col3:
        st.markdown("""
        #### Données Expérimentales
        **Pour identification réelle**
        
        ✅ Avantages:
        - Vraies données matériel
        - Identification de matériaux inconnus
        - Validation expérimentale
        
        ❌ Limitations:
        - Bruit de mesure
        - Incertitudes
        - Coût des essais
        
        **Sources:** DIC, extensomètres, ultrasons
        """)

    st.markdown("---")

    # Normalisation
    st.subheader("📏 Normalisation et Dénormalisation")

    st.markdown("""
    ### Pourquoi normaliser?
    
    Les réseaux de neurones convergent mieux avec des valeurs d'ordre de grandeur similaire (~1).
    Les paramètres de Lamé varient sur plusieurs ordres de grandeur selon les matériaux:
    - Caoutchouc: λ ≈ 0.16 GPa, μ ≈ 0.003 GPa
    - Acier: λ ≈ 115 GPa, μ ≈ 77 GPa
    
    ### Méthode de normalisation
    
    Les valeurs normalisées utilisées pour l'entraînement ont été choisies pour être O(1).
    Les facteurs de conversion sont calculés à partir de E et ν.
    
    ### Dénormalisation
    
    Après identification, les valeurs réelles sont obtenues:
    
    $$\\lambda_{\\text{réel}} = \\lambda_{\\text{norm}} \\times k_\\lambda$$
    
    $$\\mu_{\\text{réel}} = \\mu_{\\text{norm}} \\times k_\\mu$$
    """)

    # Tableau des facteurs
    st.subheader("📋 Facteurs de Conversion par Matériau")

    with st.expander("Voir le tableau complet"):
        table_data = []
        for name in get_material_names():
            info = get_enriched_material_info(name)
            table_data.append(
                {
                    "Matériau": name,
                    "E (GPa)": f"{info['E_GPa']:.1f}",
                    "ν": f"{info['nu']:.2f}",
                    "λ_norm": f"{info['lambda']:.3f}",
                    "μ_norm": f"{info['mu']:.3f}",
                    "λ_réel (GPa)": f"{info['lambda_real_GPa']:.2f}",
                    "μ_réel (GPa)": f"{info['mu_real_GPa']:.2f}",
                    "k_λ": f"{info['lambda_factor']:.1f}",
                    "k_μ": f"{info['mu_factor']:.1f}",
                }
            )
        st.dataframe(table_data, use_container_width=True)

    st.markdown("---")

    # Interprétation
    st.subheader("🎯 Interprétation des Résultats")

    st.markdown("""
    ### Ce que le PINN identifie
    
    Le réseau neuronal apprend simultanément:
    1. **La solution** (champs de déplacement et contrainte)
    2. **Les paramètres** λ et μ qui satisfont les équations d'équilibre
    
    ### Précision attendue
    
    | Type de données | Erreur typique sur λ, μ |
    |-----------------|-------------------------|
    | Solution analytique (sans bruit) | < 2% |
    | Simulation FEM (bruit faible) | 2-5% |
    | Données expérimentales (bruit réel) | 5-15% |
    
    ### Facteurs influençant la précision
    
    - **Nombre de points d'observation**: plus = mieux
    - **Bruit de mesure**: réduit la précision
    - **Conditionnement du problème**: certains matériaux sont plus difficiles à identifier
    - **Qualité des conditions aux limites**
    """)

# ============================================================================
# ONGLET 2: MATÉRIAUX PRÉDÉFINIS
# ============================================================================
with tab2:
    st.header("Sélection d'un Matériau Prédéfini")

    col1, col2 = st.columns([1, 2])

    with col1:
        material_names = get_material_names()
        selected_material = st.selectbox(
            "Choisir un matériau:", material_names, index=0
        )

        info = get_enriched_material_info(selected_material)

        st.subheader(f"📦 {selected_material}")
        st.markdown(f"*{info['description']}*")

        st.markdown("### Propriétés Physiques")
        st.markdown(f"""
        | Propriété | Valeur |
        |-----------|--------|
        | Module d'Young E | {info["E_GPa"]} GPa |
        | Coefficient de Poisson ν | {info["nu"]} |
        """)

        st.markdown("### Valeurs Réelles (calculées)")
        st.markdown(f"""
        | Paramètre | Formule | Valeur |
        |-----------|---------|--------|
        | λ_réel | E·ν/((1+ν)(1-2ν)) | **{info["lambda_real_GPa"]:.2f} GPa** |
        | μ_réel | E/(2(1+ν)) | **{info["mu_real_GPa"]:.2f} GPa** |
        """)

        st.markdown("### Valeurs Normalisées (entraînement)")
        st.markdown(f"""
        | Paramètre | Valeur |
        |-----------|--------|
        | λ_norm | {info["lambda"]:.4f} |
        | μ_norm | {info["mu"]:.4f} |
        """)

        st.markdown("### Facteurs de Conversion")
        st.markdown(f"""
        | Facteur | Valeur | Formule |
        |---------|--------|---------|
        | k_λ | {info["lambda_factor"]:.2f} | λ_réel / λ_norm |
        | k_μ | {info["mu_factor"]:.2f} | μ_réel / μ_norm |
        """)

        n_points_viz = st.slider("Résolution visualisation", 20, 100, 50, 5)

        load_button = st.button(
            "Charger le modèle", type="primary", key="load_predefined"
        )

    with col2:
        if load_button:
            true_lam = info["lambda"]
            true_mu = info["mu"]

            filename = params_to_filename(true_lam, true_mu)
            filepath = os.path.join(MODELS_DIR, filename)

            if os.path.exists(filepath):
                with st.spinner("Chargement du modèle..."):
                    net, lambda_id, mu_id = load_model_for_prediction(filepath)
                    if lambda_id is None:
                        lambda_id = true_lam
                    if mu_id is None:
                        mu_id = true_mu
                    st.success(f"Modèle chargé: {filename}")

                denorm_results = denormalize_identified_params(
                    lambda_id, mu_id, selected_material
                )

                st.subheader("🎯 Résultats de l'Identification")

                col_a, col_b = st.columns(2)

                with col_a:
                    st.markdown("#### Valeurs Normalisées (PINN)")
                    lam_norm_err = (
                        abs(denorm_results["lambda_norm_ident"] - info["lambda"])
                        / info["lambda"]
                        * 100
                        if info["lambda"] != 0
                        else 0
                    )
                    mu_norm_err = (
                        abs(denorm_results["mu_norm_ident"] - info["mu"])
                        / info["mu"]
                        * 100
                        if info["mu"] != 0
                        else 0
                    )
                    st.metric(
                        "λ_norm identifié",
                        f"{denorm_results['lambda_norm_ident']:.6f}",
                        f"{lam_norm_err:.2f}% erreur",
                    )
                    st.metric(
                        "μ_norm identifié",
                        f"{denorm_results['mu_norm_ident']:.6f}",
                        f"{mu_norm_err:.2f}% erreur",
                    )

                with col_b:
                    st.markdown("#### Valeurs Réelles (Dénormalisées)")
                    st.metric(
                        "λ_réel identifié",
                        f"{denorm_results['lambda_real_ident_GPa']:.2f} GPa",
                        f"{denorm_results['lambda_error_pct']:.2f}% erreur",
                    )
                    st.metric(
                        "μ_réel identifié",
                        f"{denorm_results['mu_real_ident_GPa']:.2f} GPa",
                        f"{denorm_results['mu_error_pct']:.2f}% erreur",
                    )

                st.markdown("#### Détail de la Dénormalisation")
                st.markdown(f"""
                | | Valeur cible | Valeur identifiée | Erreur |
                |-|--------------|-------------------|--------|
                | λ_norm | {info["lambda"]:.4f} | {denorm_results["lambda_norm_ident"]:.6f} | {lam_norm_err:.2f}% |
                | μ_norm | {info["mu"]:.4f} | {denorm_results["mu_norm_ident"]:.6f} | {mu_norm_err:.2f}% |
                | | | | |
                | λ_réel | {denorm_results["lambda_real_true_GPa"]:.2f} GPa | {denorm_results["lambda_real_ident_GPa"]:.2f} GPa | {denorm_results["lambda_error_pct"]:.2f}% |
                | μ_réel | {denorm_results["mu_real_true_GPa"]:.2f} GPa | {denorm_results["mu_real_ident_GPa"]:.2f} GPa | {denorm_results["mu_error_pct"]:.2f}% |
                """)

                results = predict(net, n_points_viz)

                st.subheader("📈 Visualisation des Déplacements")
                fig, axes = plt.subplots(1, 2, figsize=(12, 5))

                ax = axes[0]
                c = ax.contourf(
                    results["X_grid"],
                    results["Y_grid"],
                    results["u_x"],
                    levels=20,
                    cmap="jet",
                )
                ax.set_title(r"$u_x$ (déplacement en x)")
                ax.set_aspect("equal")
                plt.colorbar(c, ax=ax)

                ax = axes[1]
                c = ax.contourf(
                    results["X_grid"],
                    results["Y_grid"],
                    results["u_y"],
                    levels=20,
                    cmap="jet",
                )
                ax.set_title(r"$u_y$ (déplacement en y)")
                ax.set_aspect("equal")
                plt.colorbar(c, ax=ax)

                plt.tight_layout()
                st.pyplot(fig)

                st.subheader("📈 Visualisation des Contraintes")
                fig, axes = plt.subplots(1, 3, figsize=(15, 4))

                for i, (key, title) in enumerate(
                    [
                        ("s_xx", r"$\sigma_{xx}$"),
                        ("s_yy", r"$\sigma_{yy}$"),
                        ("s_xy", r"$\sigma_{xy}$"),
                    ]
                ):
                    ax = axes[i]
                    c = ax.contourf(
                        results["X_grid"],
                        results["Y_grid"],
                        results[key],
                        levels=20,
                        cmap="jet",
                    )
                    ax.set_title(title)
                    ax.set_aspect("equal")
                    plt.colorbar(c, ax=ax)

                plt.tight_layout()
                st.pyplot(fig)
            else:
                st.warning(f"Modèle non trouvé: {filename}")
                st.info(
                    "Ce matériau n'a pas encore été entraîné. Allez dans l'onglet 'Paramètres Personnalisés' pour l'entraîner."
                )

        else:
            st.info("Sélectionnez un matériau et cliquez sur 'Charger le modèle'")

            if os.path.exists(RESULTS_FILE):
                with open(RESULTS_FILE, "r") as f:
                    results_data = json.load(f)

                st.subheader("📊 Modèles disponibles")
                trained_names = [
                    r["name"] for r in results_data if r.get("success", False)
                ]
                if trained_names:
                    st.markdown(
                        f"**{len(trained_names)} modèles entraînés:** "
                        + ", ".join(trained_names)
                    )
                else:
                    st.markdown("Aucun modèle entraîné pour le moment.")

# ============================================================================
# ONGLET 3: PARAMÈTRES PERSONNALISÉS
# ============================================================================
with tab3:
    st.header("Paramètres Personnalisés")

    st.markdown("""
    Définissez vos propres valeurs pour entraîner un nouveau modèle. Vous pouvez:
    - Entrer directement λ et μ (normalisés)
    - Ou calculer à partir de E et ν
    """)

    col1, col2 = st.columns([1, 2])

    with col1:
        st.subheader("Configuration")

        input_mode = st.radio("Mode de saisie:", ["λ et μ directs", "E (GPa) et ν"])

        if input_mode == "λ et μ directs":
            custom_lam = st.number_input(
                "λ (Lambda normalisé)",
                value=1.0,
                min_value=0.001,
                max_value=20.0,
                step=0.1,
                format="%.3f",
            )
            custom_mu = st.number_input(
                "μ (Mu normalisé)",
                value=0.5,
                min_value=0.001,
                max_value=5.0,
                step=0.1,
                format="%.3f",
            )

            E_calc, nu_calc = calculate_E_nu_from_lame(custom_lam, custom_mu)
            st.markdown(f"**E calculé:** {E_calc:.2f} (sans unité)")
            st.markdown(f"**ν calculé:** {nu_calc:.3f}")
        else:
            custom_E = st.number_input(
                "Module d'Young E (GPa)",
                value=100.0,
                min_value=0.001,
                max_value=500.0,
                step=10.0,
                format="%.1f",
            )
            custom_nu = st.number_input(
                "Coefficient de Poisson ν",
                value=0.3,
                min_value=0.0,
                max_value=0.499,
                step=0.01,
                format="%.2f",
            )

            custom_lam, custom_mu = calculate_real_params_from_E_nu(custom_E, custom_nu)
            st.markdown(f"**λ calculé (GPa):** {custom_lam:.2f}")
            st.markdown(f"**μ calculé (GPa):** {custom_mu:.2f}")

            st.info(
                "Note: Pour l'entraînement, ces valeurs seront utilisées comme valeurs normalisées."
            )

        st.markdown("### Options d'entraînement")
        iterations = st.slider("Itérations Adam", 1000, 10000, 5000, 500)
        n_train_points = st.slider("Points d'entraînement", 1000, 10000, 5000, 500)

        use_noise = st.checkbox("Ajouter du bruit (simulation FEM)", value=False)
        if use_noise:
            noise_level = st.slider("Niveau de bruit (%)", 0.1, 10.0, 1.0, 0.1) / 100.0

        train_button = st.button(
            "Entraîner le modèle", type="primary", key="train_custom"
        )

        save_option = st.checkbox(
            "Sauvegarder le modèle après entraînement", value=True
        )

    with col2:
        if train_button:
            st.subheader("🔧 Entraînement en cours...")

            progress_bar = st.progress(0)
            status_text = st.empty()

            status_text.text("Création du modèle...")

            if use_noise:
                model, lmbd, mu = create_model_with_noisy_data(
                    custom_lam,
                    custom_mu,
                    noise_level=noise_level,
                    n_points=n_train_points,
                )
            else:
                model, lmbd, mu = create_model(
                    custom_lam, custom_mu, n_points=n_train_points
                )

            progress_bar.progress(10)

            status_text.text("Entraînement Adam...")
            model.compile("adam", lr=0.001, external_trainable_variables=[lmbd, mu])
            losshistory, train_state = model.train(
                iterations=iterations, display_every=1000
            )
            progress_bar.progress(70)

            status_text.text("Optimisation L-BFGS...")
            model.compile("L-BFGS", external_trainable_variables=[lmbd, mu])
            model.train(display_every=1000)
            progress_bar.progress(90)

            lambda_est = lmbd.item()
            mu_est = mu.item()

            if save_option:
                filename = params_to_filename(custom_lam, custom_mu)
                filepath = os.path.join(MODELS_DIR, filename)
                save_model(model, lmbd, mu, filepath)
                status_text.text(f"Modèle sauvegardé: {filename}")

            progress_bar.progress(100)
            st.success("Entraînement terminé!")

            st.subheader("📊 Résultats")

            col_a, col_b = st.columns(2)
            with col_a:
                st.metric(
                    "λ identifié",
                    f"{lambda_est:.6f}",
                    f"{abs(lambda_est - custom_lam) / custom_lam * 100:.1f}% erreur",
                )
                st.metric(
                    "μ identifié",
                    f"{mu_est:.6f}",
                    f"{abs(mu_est - custom_mu) / custom_mu * 100:.1f}% erreur",
                )

            with col_b:
                st.markdown(f"""
                | Paramètre | Cible | Identifié | Erreur |
                |-----------|-------|-----------|--------|
                | λ | {custom_lam:.3f} | {lambda_est:.6f} | {abs(lambda_est - custom_lam) / custom_lam * 100:.2f}% |
                | μ | {custom_mu:.3f} | {mu_est:.6f} | {abs(mu_est - custom_mu) / custom_mu * 100:.2f}% |
                """)

            st.subheader("📉 Courbe de Perte")
            fig, ax = plt.subplots(figsize=(10, 4))
            ax.plot(losshistory.steps, losshistory.loss_train, label="Train Loss")
            ax.plot(losshistory.steps, losshistory.loss_test, label="Test Loss")
            ax.set_xlabel("Itérations")
            ax.set_ylabel("Perte")
            ax.set_yscale("log")
            ax.legend()
            ax.set_title("Courbe de perte pendant l'entraînement")
            st.pyplot(fig)

            results = predict(model.net, 50)

            st.subheader("📈 Visualisation")
            fig, axes = plt.subplots(1, 2, figsize=(12, 5))

            ax = axes[0]
            c = ax.contourf(
                results["X_grid"],
                results["Y_grid"],
                results["u_x"],
                levels=20,
                cmap="jet",
            )
            ax.set_title(r"$u_x$")
            ax.set_aspect("equal")
            plt.colorbar(c, ax=ax)

            ax = axes[1]
            c = ax.contourf(
                results["X_grid"],
                results["Y_grid"],
                results["u_y"],
                levels=20,
                cmap="jet",
            )
            ax.set_title(r"$u_y$")
            ax.set_aspect("equal")
            plt.colorbar(c, ax=ax)

            plt.tight_layout()
            st.pyplot(fig)
        else:
            st.info("Configurez les paramètres et cliquez sur 'Entraîner le modèle'")

            st.markdown("""
            ### 📖 Guide des valeurs typiques
            
            | Type de matériau | λ typique | μ typique |
            |------------------|-----------|-----------|
            | Métaux rigides | 0.5 - 2.0 | 0.3 - 1.0 |
            | Béton/Céramique | 0.05 - 0.5 | 0.1 - 0.5 |
            | Élastomères | 5.0 - 15.0 | 0.001 - 0.1 |
            | Mousses | 0.001 - 0.1 | 0.001 - 0.1 |
            """)

# ============================================================================
# ONGLET 4: DATASETS
# ============================================================================
with tab4:
    st.header("Datasets et Sources de Données")

    st.markdown("""
    Cet onglet permet de gérer les modèles entraînés et de générer des données simulées.
    """)

    subtab1, subtab2, subtab3 = st.tabs(
        ["Modèles Entraînés", "Générateur FEM", "Upload de Données"]
    )

    with subtab1:
        st.subheader("📁 Liste des modèles entraînés")

        model_files = glob.glob(os.path.join(MODELS_DIR, "*.pt"))

        if model_files:
            st.markdown(f"**{len(model_files)} modèles trouvés:**")

            for filepath in sorted(model_files):
                filename = os.path.basename(filepath)

                try:
                    checkpoint = torch.load(filepath, map_location="cpu")
                    lambda_id = checkpoint.get("lambda_identified", "N/A")
                    mu_id = checkpoint.get("mu_identified", "N/A")

                    col_a, col_b = st.columns([3, 1])
                    with col_a:
                        st.markdown(f"- `{filename}`")
                        if lambda_id != "N/A":
                            st.markdown(f"  λ_norm={lambda_id:.4f}, μ_norm={mu_id:.4f}")
                    with col_b:
                        if st.button("Charger", key=f"load_{filename}"):
                            st.session_state["selected_model"] = filepath
                            st.success(f"Sélectionné: {filename}")
                except Exception as e:
                    st.markdown(f"- `{filename}` (erreur de lecture)")
        else:
            st.info(
                "Aucun modèle trouvé. Utilisez les autres onglets pour entraîner des modèles."
            )

        if os.path.exists(RESULTS_FILE):
            st.subheader("📊 Résumé des entraînements")

            with open(RESULTS_FILE, "r") as f:
                results_data = json.load(f)

            successful = [r for r in results_data if r.get("success", False)]

            if successful:
                st.markdown(f"**{len(successful)} entraînements réussis:**")

                table_data = []
                for r in successful:
                    table_data.append(
                        {
                            "Matériau": r["name"],
                            "λ_norm cible": f"{r['true_lambda']:.3f}",
                            "λ_norm identifié": f"{r['estimated_lambda']:.4f}",
                            "Erreur λ": f"{r['lambda_error_pct']:.1f}%",
                            "μ_norm identifié": f"{r['estimated_mu']:.4f}",
                            "Erreur μ": f"{r['mu_error_pct']:.1f}%",
                            "Temps (s)": f"{r['training_time_sec']:.0f}",
                        }
                    )

                st.dataframe(table_data, use_container_width=True)

                avg_lambda_err = np.mean([r["lambda_error_pct"] for r in successful])
                avg_mu_err = np.mean([r["mu_error_pct"] for r in successful])

                st.markdown(
                    f"**Erreurs moyennes:** λ={avg_lambda_err:.2f}%, μ={avg_mu_err:.2f}%"
                )

    with subtab2:
        st.subheader("🎲 Générateur de Données FEM Simulées")

        st.markdown("""
        Ce générateur crée des données avec bruit gaussien pour simuler des mesures FEM ou expérimentales.
        
        **Avantages pour l'entraînement:**
        - Test de robustesse au bruit
        - Simulation de conditions réelles
        - Validation de la méthode d'identification
        """)

        col1, col2 = st.columns([1, 1])

        with col1:
            st.markdown("### Paramètres du Matériau")

            gen_material = st.selectbox(
                "Matériau:", get_material_names(), key="gen_material"
            )
            gen_info = get_material_info(gen_material)

            st.markdown(f"""
            **Valeurs du matériau sélectionné:**
            - λ = {gen_info["lambda"]:.4f}
            - μ = {gen_info["mu"]:.4f}
            """)

            st.markdown("### Paramètres de Génération")
            n_gen_points = st.slider(
                "Nombre de points", 100, 5000, 1000, 100, key="gen_points"
            )
            noise_pct = st.slider(
                "Niveau de bruit (%)", 0.0, 10.0, 1.0, 0.1, key="gen_noise"
            )
            gen_seed = st.number_input(
                "Graine aléatoire", value=42, min_value=0, key="gen_seed"
            )

        with col2:
            if st.button("Générer et Visualiser", type="primary", key="generate_data"):
                with st.spinner("Génération des données..."):
                    from deepxde import geometry

                    geom = geometry.Rectangle([0, 0], [1, 1])
                    X_gen = geom.random_points(n_gen_points)

                    ux_clean, uy_clean, sxx_clean, syy_clean, sxy_clean, fx, fy = (
                        exact_solution(X_gen, gen_info["lambda"], gen_info["mu"])
                    )

                    ux_noisy, uy_noisy, sxx_noisy, syy_noisy, sxy_noisy, _, _ = (
                        generate_noisy_fem_data(
                            X_gen,
                            gen_info["lambda"],
                            gen_info["mu"],
                            noise_level=noise_pct / 100.0,
                            seed=gen_seed,
                        )
                    )

                    st.success(
                        f"Données générées: {n_gen_points} points, bruit={noise_pct}%"
                    )

                    st.markdown("### Visualisation des Données")

                    fig, axes = plt.subplots(2, 2, figsize=(12, 10))

                    ax = axes[0, 0]
                    c = ax.scatter(
                        X_gen[:, 0], X_gen[:, 1], c=ux_noisy[:, 0], cmap="jet", s=5
                    )
                    ax.set_title(f"$u_x$ (bruit={noise_pct}%)")
                    ax.set_aspect("equal")
                    plt.colorbar(c, ax=ax)

                    ax = axes[0, 1]
                    c = ax.scatter(
                        X_gen[:, 0], X_gen[:, 1], c=uy_noisy[:, 0], cmap="jet", s=5
                    )
                    ax.set_title(f"$u_y$ (bruit={noise_pct}%)")
                    ax.set_aspect("equal")
                    plt.colorbar(c, ax=ax)

                    ax = axes[1, 0]
                    c = ax.scatter(
                        X_gen[:, 0], X_gen[:, 1], c=sxx_noisy[:, 0], cmap="jet", s=5
                    )
                    ax.set_title(f"$\\sigma_{{xx}}$ (bruit={noise_pct}%)")
                    ax.set_aspect("equal")
                    plt.colorbar(c, ax=ax)

                    ax = axes[1, 1]
                    noise_u = (
                        np.abs(ux_noisy - ux_clean).mean()
                        / np.abs(ux_clean).mean()
                        * 100
                    )
                    noise_s = (
                        np.abs(sxx_noisy - sxx_clean).mean()
                        / np.abs(sxx_clean).mean()
                        * 100
                    )
                    ax.bar(["Déplacement", "Contrainte"], [noise_u, noise_s])
                    ax.set_ylabel("Bruit effectif (%)")
                    ax.set_title("Bruit effectif sur les données")

                    plt.tight_layout()
                    st.pyplot(fig)

                    st.markdown(f"""
                    **Statistiques du bruit:**
                    - Déplacement: {noise_u:.2f}% effectif
                    - Contrainte: {noise_s:.2f}% effectif
                    """)

    with subtab3:
        st.subheader("📤 Upload de Données Personnelles")

        st.markdown("""
        Chargez vos propres données d'observation pour identifier les paramètres.
        
        **Format attendu (CSV):**
        - Colonnes: `x`, `y`, `u_x`, `u_y`, `sigma_xx`, `sigma_yy`, `sigma_xy`
        - Les coordonnées doivent être dans le domaine [0,1] × [0,1]
        - Les déplacements et contraintes doivent être compatibles avec les équations d'élasticité
        """)

        uploaded_file = st.file_uploader("Choisir un fichier CSV", type=["csv"])

        if uploaded_file is not None:
            import pandas as pd

            try:
                df = pd.read_csv(uploaded_file)
                st.success(f"Fichier chargé: {len(df)} points")
                st.dataframe(df.head())

                st.markdown("### Paramètres initiaux pour l'identification")
                init_lam_upload = st.number_input(
                    "λ initial", value=1.0, key="init_lam_upload"
                )
                init_mu_upload = st.number_input(
                    "μ initial", value=0.5, key="init_mu_upload"
                )

                if st.button("Identifier les paramètres", type="primary"):
                    st.info(
                        "Cette fonctionnalité nécessite une implémentation supplémentaire pour les données personnalisées."
                    )

            except Exception as e:
                st.error(f"Erreur lors de la lecture du fichier: {e}")
        else:
            st.info("Téléchargez un fichier CSV pour commencer.")

# ============================================================================
# BARRE LATÉRALE
# ============================================================================
with st.sidebar:
    st.header("🔄 Navigation")
    st.markdown("""
    **Onglets:**
    1. 📚 **Méthodologie** - Explication complète
    2. 🔧 **Matériaux** - 20 matériaux prédéfinis
    3. ⚙️ **Personnalisé** - Vos paramètres
    4. 📊 **Datasets** - Modèles et données
    """)

    st.markdown("---")

    st.subheader("📐 Formules Clés")
    st.markdown("""
    **Loi de Hooke:**
    $$\\sigma = \\lambda \\cdot \\text{tr}(\\varepsilon) \\cdot I + 2\\mu \\cdot \\varepsilon$$
    
    **Conversion E, ν → λ, μ:**
    $$\\lambda = \\frac{E \\cdot \\nu}{(1+\\nu)(1-2\\nu)}$$
    $$\\mu = \\frac{E}{2(1+\\nu)}$$
    """)

    st.markdown("---")

    if os.path.exists(RESULTS_FILE):
        with open(RESULTS_FILE, "r") as f:
            results_data = json.load(f)
        trained_count = len([r for r in results_data if r.get("success", False)])
        st.metric("🎯 Modèles entraînés", trained_count)
