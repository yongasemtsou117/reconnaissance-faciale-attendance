# Reconnaissance faciale - systeme de presence

Application Flask de reconnaissance faciale en temps reel avec suivi des
presences. Version reecrite a partir du projet original `Face_Recognition_2`
pour permettre un deploiement en ligne reel.

## Changements par rapport a la version originale

- **Camera cote navigateur** : l'original utilisait `cv2.VideoCapture(0)`, qui
  capture la camera de la machine faisant tourner le serveur. Ca ne fonctionne
  pas une fois deploye sur un hebergeur cloud (pas de camera physique sur le
  serveur). La nouvelle version capture la video dans le navigateur du
  visiteur (`getUserMedia`) et envoie des frames au serveur via
  `/process_frame` pour analyse. N'importe quel visiteur peut utiliser sa
  propre camera, peu importe ou tourne le serveur.
- **Changement de camera reimplemente** : la version originale avait un bouton
  et un appel a `/switch_camera` qui n'existaient nulle part (feature morte).
  C'est maintenant gere cote navigateur via `navigator.mediaDevices.enumerateDevices()`.
- **Authentification ajoutee** : toutes les routes (sauf `/login`) exigent une
  session authentifiee. Sans ca, n'importe qui visitant l'URL publique
  pourrait effacer les presences ou ajouter des visages.
- **`debug=False` par defaut**, controle par la variable d'environnement
  `FLASK_DEBUG`. Le mode debug de Flask expose un debogueur qui permet
  l'execution de code arbitraire, a ne jamais activer publiquement.
- **Photos de celebrites retirees** du dossier `attendance/` (droit a l'image),
  seule ta propre photo (`blaise.jpg`) a ete conservee. Ajoute d'autres
  personnes via le bouton "Ajouter un visage connu" dans l'app.

## Lancer en local

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

copy .env.example .env          # puis modifie APP_PASSWORD et FLASK_SECRET_KEY
python app.py
```

Ouvre http://127.0.0.1:5000, connecte-toi avec le mot de passe defini dans
`.env`, et autorise l'acces a la camera quand le navigateur le demande.

## Deployer en ligne

L'app est prete pour un hebergeur type Render / Railway / Fly.io (fichier
`Procfile` inclus, utilise `gunicorn`).

Etapes generales :
1. Pousser ce dossier sur un depot Git (GitHub, etc.)
2. Creer un nouveau service web sur l'hebergeur, connecte au depot
3. Definir les variables d'environnement `APP_PASSWORD`, `FLASK_SECRET_KEY` et
   `PYTHON_VERSION=3.11.9` (obligatoire, ne pas laisser les valeurs par defaut
   generees automatiquement)
4. **Build Command** (a definir explicitement, ne pas laisser la valeur par
   defaut) :
   ```
   pip install -r requirements.txt && pip install --no-deps face-recognition==1.3.0
   ```
5. **Start Command** : `gunicorn app:app` (deja dans `Procfile`)

Note : `face-recognition` depend normalement de `dlib`, qui necessite une
compilation C++ tres gourmande en RAM (peut depasser 8 Go et faire echouer le
build sur un palier gratuit). `requirements.txt` installe `dlib-bin` a la
place (wheel precompile, aucune compilation), et `face-recognition` est
installe separement avec `--no-deps` pour eviter que pip ne retelecharge et
recompile `dlib` par-dessus.

## Limitations connues

- `face_recognition` (modele HOG) est precis mais gourmand en CPU ; sur un
  serveur avec peu de ressources, la reconnaissance peut etre lente avec
  plusieurs utilisateurs simultanes.
- Un seul mot de passe partage protege l'app (pas de comptes utilisateurs
  distincts). Suffisant pour un usage personnel/demo, pas pour une vraie
  gestion multi-utilisateurs avec permissions.
