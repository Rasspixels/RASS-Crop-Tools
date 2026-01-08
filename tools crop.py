import os
import sys
import customtkinter as ctk
from tkinter import filedialog, messagebox
from PIL import Image, ImageTk
import cv2
import numpy as np
import urllib.request
import webbrowser
import threading

# --- Configuration de l'apparence ---
ctk.set_appearance_mode("dark")
ctk.set_default_color_theme("blue")

# --- Fonction pour trouver le chemin absolu des ressources ---
def resource_path(relative_path):
    """ Trouve le chemin correct pour les fichiers (images/xml) """
    try:
        base_path = sys._MEIPASS
    except Exception:
        base_path = os.path.dirname(os.path.abspath(__file__))
    return os.path.join(base_path, relative_path)

# --- Gestion intelligente des fichiers Cascade (IA) ---
def get_cascades():
    """ Télécharge et charge les modèles de détection (Face + Profil) """
    cascades = {}
    models = {
        'frontal': 'haarcascade_frontalface_default.xml',
        'profile': 'haarcascade_profileface.xml' # Ajout pour améliorer la détection
    }
    
    opencv_data = cv2.data.haarcascades
    
    for key, name in models.items():
        # 1. Chercher dans OpenCV
        path = os.path.join(opencv_data, name)
        
        # 2. Si pas trouvé, chercher localement
        if not os.path.exists(path):
            path = resource_path(name)
            
            # 3. Si toujours pas trouvé, télécharger depuis GitHub
            if not os.path.exists(path):
                url = f"https://raw.githubusercontent.com/opencv/opencv/master/data/haarcascades/{name}"
                try:
                    print(f"Téléchargement du modèle {key}...")
                    urllib.request.urlretrieve(url, path)
                except Exception as e:
                    print(f"Impossible de télécharger {name}: {e}")
                    continue
        
        cascades[key] = path
        
    return cascades

class RASSCropTools(ctk.CTk):
    def __init__(self):
        super().__init__()

        self.title("RASS Crop Tools v1.3")
        self.geometry("500x900") # Légèrement plus grand pour tout contenir
        self.resizable(False, False)
        self.configure(fg_color="#2B3040") 

        # Set window icon using a reliable method for Windows
        try:
            icon_path = resource_path("rass.ico")
            if os.path.exists(icon_path):
                self.iconbitmap(icon_path)
        except Exception as e:
            print(f"Erreur lors de la définition de l'icône de la fenêtre : {e}")

        # Variables
        self.input_path = ctk.StringVar()
        self.output_path = ctk.StringVar()
        self.size_val = ctk.StringVar(value="500")
        self.format_val = ctk.StringVar(value="Original")
        self.prefix_val = ctk.StringVar(value="")
        self.suffix_val = ctk.StringVar(value="")
        self.face_detect_var = ctk.BooleanVar(value=True)
        self.margin_val = ctk.DoubleVar(value=0.5)

        # Chargement des icônes
        self.load_assets()

        # --- UI HEADER ---
        self.label_title = ctk.CTkLabel(self, text="RASS CROP TOOLS", font=ctk.CTkFont(size=28, weight="bold"), text_color="white")
        self.label_title.pack(pady=(30, 5))
        self.label_v = ctk.CTkLabel(self, text="version 1.3 (Stable)", font=ctk.CTkFont(size=14), text_color="#7F8C9A")
        self.label_v.pack(pady=(0, 20))

        # --- CONTENEUR PRINCIPAL ---
        self.main_container = ctk.CTkFrame(self, fg_color="#1F2633", corner_radius=15)
        self.main_container.pack(pady=10, padx=25, fill="x")

        # Dossiers
        self.create_folder_field("Dossier Source :", "Dossier des images...", self.input_path, self.select_input)
        self.create_folder_field("Dossier Sortie :", "Dossier de sauvegarde...", self.output_path, self.select_output, pady_top=10)

        # Paramètres (Nommage + Taille)
        frame_params = ctk.CTkFrame(self.main_container, fg_color="transparent")
        frame_params.pack(pady=15, padx=15, fill="x")

        # Grille de saisie
        ctk.CTkLabel(frame_params, text="Préf. :", text_color="#BDC3C7").grid(row=0, column=0, sticky="w", padx=2)
        ctk.CTkEntry(frame_params, textvariable=self.prefix_val, width=190, fg_color="#2B394A", border_color="#2B394A", text_color="white").grid(row=1, column=0, padx=(0, 10), pady=(0, 10))
        
        ctk.CTkLabel(frame_params, text="Suff. :", text_color="#BDC3C7").grid(row=0, column=1, sticky="w", padx=2)
        ctk.CTkEntry(frame_params, textvariable=self.suffix_val, width=190, fg_color="#2B394A", border_color="#2B394A", text_color="white").grid(row=1, column=1, pady=(0, 10))

        ctk.CTkLabel(frame_params, text="Taille (px) :", text_color="#BDC3C7").grid(row=2, column=0, sticky="w", padx=2)
        ctk.CTkEntry(frame_params, textvariable=self.size_val, width=190, fg_color="#2B394A", border_color="#2B394A", text_color="white").grid(row=3, column=0, padx=(0, 10))
        
        ctk.CTkLabel(frame_params, text="Format :", text_color="#BDC3C7").grid(row=2, column=1, sticky="w", padx=2)
        ctk.CTkComboBox(frame_params, values=["Original", "JPEG", "PNG", "WEBP"], variable=self.format_val, width=190, fg_color="#2B394A", border_color="#2B394A", button_color="#4E6376", dropdown_fg_color="#2B394A", text_color="white").grid(row=3, column=1)

        # --- SECTION IA ---
        self.frame_ai = ctk.CTkFrame(self.main_container, fg_color="#253040", corner_radius=10)
        self.frame_ai.pack(pady=20, padx=15, fill="x")
        
        self.check_face = ctk.CTkCheckBox(self.frame_ai, text="Détection de visage (Face & Profil)", variable=self.face_detect_var, font=ctk.CTkFont(weight="bold"), text_color="white", fg_color="#2ECC71", hover_color="#27AE60", checkmark_color="white")
        self.check_face.pack(pady=(15, 10))
        
        ctk.CTkLabel(self.frame_ai, text="MARGE (ZOOM)", font=ctk.CTkFont(size=12, weight="bold"), text_color="#BDC3C7").pack()
        
        f_slider = ctk.CTkFrame(self.frame_ai, fg_color="transparent")
        f_slider.pack(fill="x", padx=20, pady=(5, 15))
        ctk.CTkLabel(f_slider, text="Zoom +", text_color="#7F8C9A", font=ctk.CTkFont(size=10)).pack(side="left")
        
        # --- CORRECTION DU BUG HOVER_COLOR ICI ---
        self.slider_margin = ctk.CTkSlider(f_slider, from_=0.2, to=0.9, variable=self.margin_val, progress_color="#2ECC71", button_color="#2ECC71", button_hover_color="#209E5A")
        self.slider_margin.pack(side="left", fill="x", expand=True, padx=10)
        
        ctk.CTkLabel(f_slider, text="Zoom -", text_color="#7F8C9A", font=ctk.CTkFont(size=10)).pack(side="right")

        # Bouton Action
        self.btn_run = ctk.CTkButton(self.main_container, text="LANCER LE TRAITEMENT", command=self.process_images, height=50, fg_color="#2ECC71", hover_color="#27AE60", font=ctk.CTkFont(size=16, weight="bold"), image=self.icon_play, compound="left")
        self.btn_run.pack(pady=(10, 20), padx=15, fill="x")
        
        self.progressbar = ctk.CTkProgressBar(self.main_container, width=400, progress_color="#2ECC71"); self.progressbar.set(0)

        # --- PIED DE PAGE ---
        self.frame_footer = ctk.CTkFrame(self, fg_color="transparent")
        self.frame_footer.pack(pady=10, fill="x")
        
        # LOGO CORRIGÉ
        if self.icon_logo:
            self.lbl_logo = ctk.CTkLabel(self.frame_footer, image=self.icon_logo, text="")
            self.lbl_logo.pack(pady=5)
        else:
            ctk.CTkLabel(self.frame_footer, text="(Logo introuvable)", text_color="red", font=("Arial", 10)).pack()
        
        ctk.CTkLabel(self.frame_footer, text="Created by Fenohery Rass", font=ctk.CTkFont(size=14, weight="bold"), text_color="white").pack(pady=(5, 0))
        
        # Liens
        self.create_link("https://rasspixels.framer.wiki", "https://rasspixels.framer.wiki", "#3498DB")
        self.create_link("WhatsApp : 0327824871", "https://wa.me/261327824871", "#2ECC71")
        
        ctk.CTkLabel(self.frame_footer, text="version RCT-1.3", font=ctk.CTkFont(size=10, slant="italic"), text_color="#7F8C9A").pack(pady=10)

    def load_assets(self):
        """ Charge les images de manière sécurisée """
        self.icon_folder = self._load_img("folder.png", (20, 20))
        self.icon_play = self._load_img("play.png", (20, 20))
        self.icon_logo = self._load_img("rass.png", (80, 80)) # ou avatar.png

    def _load_img(self, name, size):
        path = resource_path(name)
        if os.path.exists(path):
            try:
                img = Image.open(path).resize(size, Image.Resampling.LANCZOS)
                return ctk.CTkImage(light_image=img, dark_image=img, size=size)
            except: pass
        return None

    def create_link(self, text, url, color):
        l = ctk.CTkLabel(self.frame_footer, text=text, text_color=color, cursor="hand2", font=ctk.CTkFont(underline=True))
        l.pack(pady=2)
        l.bind("<Button-1>", lambda e: webbrowser.open(url))

    def create_folder_field(self, label, placeh, var, cmd, pady_top=0):
        f = ctk.CTkFrame(self.main_container, fg_color="transparent")
        f.pack(pady=(pady_top, 5), padx=15, fill="x")
        ctk.CTkLabel(f, text=label, text_color="#BDC3C7").pack(anchor="w")
        fi = ctk.CTkFrame(f, fg_color="transparent")
        fi.pack(fill="x")
        ctk.CTkEntry(fi, textvariable=var, placeholder_text=placeh, fg_color="#2B394A", border_color="#2B394A", text_color="white").pack(side="left", fill="x", expand=True, padx=(0, 10))
        ctk.CTkButton(fi, text="Parcourir", width=90, command=cmd, fg_color="#4E6376", hover_color="#3E5061", image=self.icon_folder).pack(side="right")

    def select_input(self): self.input_path.set(filedialog.askdirectory())
    def select_output(self): self.output_path.set(filedialog.askdirectory())

    def process_images(self):
        if not self.input_path.get() or not self.output_path.get():
            messagebox.showwarning("Erreur", "Veuillez sélectionner les dossiers.")
            return
        threading.Thread(target=self._run_thread, daemon=True).start()

    def _run_thread(self):
        try:
            # 1. Chargement des modèles
            cascades_paths = get_cascades()
            face_cascade = cv2.CascadeClassifier(cascades_paths.get('frontal', ''))
            profile_cascade = cv2.CascadeClassifier(cascades_paths.get('profile', ''))
            
            # 2. Liste fichiers
            in_d, out_d = self.input_path.get(), self.output_path.get()
            exts = ('.png', '.jpg', '.jpeg', '.webp', '.bmp')
            files = [f for f in os.listdir(in_d) if f.lower().endswith(exts)]
            
            if not files:
                messagebox.showinfo("Info", "Aucune image trouvée.")
                return

            self.btn_run.configure(state="disabled", text="Traitement...", fg_color="#7F8C9A")
            self.progressbar.pack(pady=(0, 20), padx=15)
            
            errors = 0
            
            for i, filename in enumerate(files):
                try:
                    full_path = os.path.join(in_d, filename)
                    # Ouverture PIL
                    pil_img = Image.open(full_path).convert("RGB")
                    w, h = pil_img.size
                    
                    # --- DETECTION AMÉLIORÉE ---
                    final_crop = None
                    
                    if self.face_detect_var.get():
                        # Conversion OpenCV
                        cv_img = cv2.cvtColor(np.array(pil_img), cv2.COLOR_RGB2BGR)
                        gray = cv2.cvtColor(cv_img, cv2.COLOR_BGR2GRAY)
                        
                        # A. Tentative Frontale (Réglages affinés)
                        faces = face_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(30, 30))
                        
                        # B. Tentative Profil (Si frontal échoue)
                        if len(faces) == 0 and os.path.exists(cascades_paths.get('profile', '')):
                            faces = profile_cascade.detectMultiScale(gray, scaleFactor=1.05, minNeighbors=4, minSize=(30, 30))

                        if len(faces) > 0:
                            # Prendre le plus grand visage
                            (x, y, wf, hf) = max(faces, key=lambda f: f[2] * f[3])
                            
                            # Calcul du centre du visage
                            cx, cy = x + wf//2, y + hf//2
                            
                            # Calcul de la taille du carré final basé sur le zoom
                            # Marge 0.5 = Zoom normal. 
                            # Si l'utilisateur met le slider à 1.0 (Zoom Max), le carré = taille du visage
                            # Si slider à 0.2 (Zoom Min), le carré = très grand
                            zoom = max(0.1, self.margin_val.get()) 
                            side = int(max(wf, hf) / zoom)
                            
                            final_crop = (cx, cy, side)
                    
                    # Si pas de visage ou détection désactivée -> Centre de l'image
                    if final_crop is None:
                        final_crop = (w//2, h//2, min(w, h))

                    # --- CALCUL DU RECADRAGE SÉCURISÉ ---
                    cx, cy, side = final_crop
                    side = min(side, w, h) # Ne pas dépasser la taille image
                    
                    half_s = side // 2
                    
                    # Coordonnées (Left, Top, Right, Bottom)
                    # On s'assure de rester dans l'image avec max/min
                    left = max(0, min(cx - half_s, w - side))
                    top = max(0, min(cy - half_s, h - side))
                    right = left + side
                    bottom = top + side

                    # Crop & Resize
                    img_res = pil_img.crop((left, top, right, bottom))
                    ts = int(self.size_val.get())
                    img_res = img_res.resize((ts, ts), Image.Resampling.LANCZOS)
                    
                    # Sauvegarde
                    fmt = self.format_val.get()
                    f_ext = os.path.splitext(filename)[1] if fmt == "Original" else f".{fmt.lower()}"
                    if fmt == "JPEG": img_res = img_res.convert("RGB")
                    
                    new_name = f"{self.prefix_val.get()}{os.path.splitext(filename)[0]}{self.suffix_val.get()}{f_ext}"
                    img_res.save(os.path.join(out_d, new_name), quality=95)

                except Exception as e:
                    print(f"Erreur {filename}: {e}")
                    errors += 1
                
                self.progressbar.set((i + 1) / len(files))

            self.progressbar.pack_forget()
            self.btn_run.configure(state="normal", text="LANCER LE TRAITEMENT", fg_color="#2ECC71")
            
            res_msg = "Terminé avec succès !"
            if errors > 0: res_msg += f"\n(Mais {errors} images ont été ignorées)"
            messagebox.showinfo("RASS Crop Tools", res_msg)
            
        except Exception as global_e:
            messagebox.showerror("Erreur Critique", str(global_e))
            self.btn_run.configure(state="normal", text="LANCER LE TRAITEMENT")

if __name__ == "__main__":
    app = RASSCropTools()
    app.mainloop()