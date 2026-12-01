import os
import joblib
import numpy as np
import pandas as pd
from scipy.spatial.distance import jensenshannon

os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import keras
from keras.models import Sequential, load_model
from keras.layers import Input, Dense, LeakyReLU, BatchNormalization
from keras.optimizers import Adam
from sklearn.preprocessing import MinMaxScaler


class NetworkAttackGAN:
    """
    Tabular GAN for synthesizing realistic network attack vectors (SYN Floods,
    Port Scans, Stealth Probes, UDP Bursts) and computing distribution fidelity metrics.
    """

    def __init__(self, feature_dim=6, latent_dim=16):
        self.feature_dim = feature_dim
        self.latent_dim = latent_dim
        self.scaler = MinMaxScaler(feature_range=(-1, 1))
        self.g_losses = []
        self.d_losses = []

        self.generator = self._build_generator()
        self.discriminator = self._build_discriminator()
        self.gan = self._build_gan()

    def _build_generator(self):
        return Sequential([
            Input(shape=(self.latent_dim,)),
            Dense(64),
            LeakyReLU(negative_slope=0.2),
            BatchNormalization(),
            Dense(128),
            LeakyReLU(negative_slope=0.2),
            BatchNormalization(),
            Dense(self.feature_dim, activation='tanh')
        ], name="Generator")

    def _build_discriminator(self):
        model = Sequential([
            Input(shape=(self.feature_dim,)),
            Dense(128),
            LeakyReLU(negative_slope=0.2),
            Dense(64),
            LeakyReLU(negative_slope=0.2),
            Dense(1, activation='sigmoid')
        ], name="Discriminator")
        model.compile(
            optimizer=Adam(learning_rate=0.0002, beta_1=0.5),
            loss='binary_crossentropy',
            metrics=['accuracy']
        )
        return model

    def _build_gan(self):
        self.discriminator.trainable = False
        model = Sequential([self.generator, self.discriminator], name="Tabular_Attack_GAN")
        model.compile(
            optimizer=Adam(learning_rate=0.0002, beta_1=0.5),
            loss='binary_crossentropy'
        )
        return model

    @staticmethod
    def generate_seed_attacks(reference_df, n_seeds=360):
        """Creates 4 realistic attack profiles including stealthy low-rate probes."""
        np.random.seed(42)
        seeds = []
        cols = reference_df.columns.tolist()

        for i in range(n_seeds):
            attack_type = i % 4
            row = {}

            if attack_type == 0:
                # Profile 1: SYN Flood / Volumetric Burst
                row['src_port'] = np.random.randint(1024, 65535)
                row['dst_port'] = np.random.choice([80, 443, 22, 53])
                row['protocol'] = 6
                row['packet_size'] = np.random.randint(40, 120)
                row['flow_duration'] = np.random.uniform(0.0001, 0.004)
                row['packet_rate'] = np.random.uniform(1200.0, 6000.0)
            elif attack_type == 1:
                # Profile 2: Vertical Port Scan
                row['src_port'] = np.random.randint(40000, 65535)
                row['dst_port'] = np.random.randint(1, 1024)
                row['protocol'] = 6
                row['packet_size'] = np.random.randint(44, 84)
                row['flow_duration'] = np.random.uniform(0.001, 0.015)
                row['packet_rate'] = np.random.uniform(450.0, 1800.0)
            elif attack_type == 2:
                # Profile 3: UDP Amplification Spike
                row['src_port'] = np.random.randint(1024, 65535)
                row['dst_port'] = np.random.choice([53, 123, 1900, 8080])
                row['protocol'] = 17
                row['packet_size'] = np.random.randint(1150, 1500)
                row['flow_duration'] = np.random.uniform(0.0005, 0.008)
                row['packet_rate'] = np.random.uniform(900.0, 4500.0)
            else:
                # Profile 4: Stealthy / Slow Reconnaissance (harder boundary case)
                row['src_port'] = np.random.randint(1024, 65535)
                row['dst_port'] = np.random.choice([21, 22, 23, 445, 3389])
                row['protocol'] = 6
                row['packet_size'] = np.random.randint(60, 320)
                row['flow_duration'] = np.random.uniform(0.01, 0.15)
                row['packet_rate'] = np.random.uniform(180.0, 650.0)

            seeds.append([row.get(c, 0.0) for c in cols])

        return pd.DataFrame(seeds, columns=cols)

    def train(self, seed_df, epochs=500, batch_size=32):
        real_data = self.scaler.fit_transform(seed_df.values)
        n_samples = real_data.shape[0]

        real_labels = np.ones((batch_size, 1)) * 0.9
        fake_labels = np.zeros((batch_size, 1))

        self.g_losses = []
        self.d_losses = []

        for _ in range(epochs):
            idx = np.random.randint(0, n_samples, batch_size)
            real_batch = real_data[idx]

            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            fake_batch = self.generator.predict(noise, verbose=0)

            self.discriminator.trainable = True
            d_loss_real = self.discriminator.train_on_batch(real_batch, real_labels)
            d_loss_fake = self.discriminator.train_on_batch(fake_batch, fake_labels)
            d_loss = 0.5 * (float(d_loss_real[0]) + float(d_loss_fake[0]))

            noise = np.random.normal(0, 1, (batch_size, self.latent_dim))
            self.discriminator.trainable = False
            g_loss = float(self.gan.train_on_batch(noise, np.ones((batch_size, 1))))

            self.d_losses.append(round(d_loss, 4))
            self.g_losses.append(round(g_loss, 4))

        return {"d_loss": self.d_losses, "g_loss": self.g_losses}

    @staticmethod
    def compute_fidelity_metrics(seed_df, synth_df):
        """Computes Jensen-Shannon Divergence (tabular analogue to FID/IS) across features."""
        js_scores = []
        for col in seed_df.columns:
            p_hist, bin_edges = np.histogram(seed_df[col], bins=15, density=True)
            q_hist, _ = np.histogram(synth_df[col], bins=bin_edges, density=True)
            p_prob = (p_hist + 1e-8) / np.sum(p_hist + 1e-8)
            q_prob = (q_hist + 1e-8) / np.sum(q_hist + 1e-8)
            js_scores.append(float(jensenshannon(p_prob, q_prob)))
        mean_js = float(np.mean(js_scores))
        fidelity_pct = max(0.0, min(100.0, (1.0 - mean_js) * 100.0))
        return {
            "mean_js_divergence": round(mean_js, 4),
            "distribution_fidelity_pct": round(fidelity_pct, 2)
        }

    def save_artifacts(self, model_dir):
        os.makedirs(model_dir, exist_ok=True)
        self.generator.save(os.path.join(model_dir, "gan_generator.keras"))
        joblib.dump(self.scaler, os.path.join(model_dir, "gan_scaler.pkl"))

    @staticmethod
    def _postprocess_df(df_synth):
        if 'src_port' in df_synth.columns:
            df_synth['src_port'] = df_synth['src_port'].clip(1, 65535).round().astype(int)
        if 'dst_port' in df_synth.columns:
            df_synth['dst_port'] = df_synth['dst_port'].clip(1, 65535).round().astype(int)
        if 'protocol' in df_synth.columns:
            # Map continuous output cleanly to valid transport protocol numbers (TCP=6, UDP=17)
            df_synth['protocol'] = np.where(df_synth['protocol'] >= 11.5, 17, 6).astype(int)
        if 'packet_size' in df_synth.columns:
            df_synth['packet_size'] = df_synth['packet_size'].clip(40, 1500).round().astype(int)
        if 'flow_duration' in df_synth.columns:
            df_synth['flow_duration'] = df_synth['flow_duration'].clip(0.0001, 60.0)
        if 'packet_rate' in df_synth.columns:
            df_synth['packet_rate'] = df_synth['packet_rate'].clip(1.0, 10000.0)
        return df_synth

    def generate_synthetic_attacks(self, n_samples, columns):
        noise = np.random.normal(0, 1, (n_samples, self.latent_dim))
        generated_scaled = self.generator.predict(noise, verbose=0)
        generated_unscaled = self.scaler.inverse_transform(generated_scaled)
        return self._postprocess_df(pd.DataFrame(generated_unscaled, columns=columns))

    @classmethod
    def generate_from_saved(cls, model_dir, n_samples, columns, latent_dim=16):
        gen_path = os.path.join(model_dir, "gan_generator.keras")
        scaler_path = os.path.join(model_dir, "gan_scaler.pkl")
        generator = load_model(gen_path)
        scaler = joblib.load(scaler_path)

        noise = np.random.normal(0, 1, (n_samples, latent_dim))
        generated_scaled = generator.predict(noise, verbose=0)
        generated_unscaled = scaler.inverse_transform(generated_scaled)
        return cls._postprocess_df(pd.DataFrame(generated_unscaled, columns=columns))