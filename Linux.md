# Tutorial su come configurare un ambiente di sviluppo per eseguire programmi IA utilizzando ROCm

## Capitoli

* ### [Premessa](#my-premessa)

* ### [A cosa serve questa guida](#my-a-cosa-serve-questa-guida)

* ### [A cosa non serve questa guida](#my-a-cosa-non-serve-questa-guida)

* ### [Prerequisiti](#my-prerequisiti)

* ### [Glossario e comandi di base](#my-glossario-e-comandi-di-base)

* ### [Creazione dell'ambiente tramite distrobox](#my-creazione-dell'ambiente-tramite-distrobox)

* ### [Setup di pytorch nel container](#my-setup-pytorch-nel-container)

* ### [Utilizzo di un generico programma](#my-utilizzo-di-un-generico-programma)

* ### LLM
  
  * #### [Llamacpp](#my-llamacpp)

  * #### [Koboldcpp](#my-koboldcpp)

  * #### [vllm](#my-vllm)

* ### Immagini
  
  * #### [ComfyUI](#my-comfyui)
  
  * #### [SwarmUI](#my-swarmui)
  
  * #### [Wan2GP](#my-wan2gp)

* ### Quantizzazione
  
  * #### [Bitsandbytes](#my-bitsandbytes)
  
  * #### [AutoAWQ](#my-autoawq)
  
  * #### [GPTQModel](#my-gptqmodel)

  * #### [HQQ](#my-hqq)
  
  * #### [compressed-tensors](#my-compressed-tensors)
  
  * #### [FBGEMM](#my-fbgemm)
  
  * #### [torchao](#my-torchao)
  
  * #### [ExLlamaV2](#my-exllamav2)
  
  * #### [MLC](#my-mlc)
  
  * #### [llm-compressor](#my-llm-compressor)

* ### Librerie
  
  * #### [ONNX Runtime](#my-onnxruntime)
  
  * #### [Tensorflow](#my-tensorflow)
  
  * #### [JAX](#my-jax)
  
  * #### [CTranslate2](#my-ctranslate2) **FEEDBACK**
  
  * #### [Flash Attention](#my-flashattention) **NON PROPRIO FUNZIONANTE**
  
  * #### [xformers](#my-xformers) **NON FUNZIONANTE**

* ### Fine-tuning
  
  * #### [LLama-factory](#my-llama-factory)
  
  * #### [axolotl](#my-axolotl)
  
  * #### [lightning](#my-lightning)
  
  * #### [torchtune](#my-torchtune)
  
  * #### [Unsloth](#my-unsloth) **TESTING**

* ### [Link utili](#my-link-utili)

***

### <a id="my-premessa">Premessa:</a>

Questa guida verrà sicuramente ampliata e corretta nel tempo. In caso di problemi o se si vogliono suggerire modifiche siete fortemente invitati a farlo. Questa guida è fatta da persone per le persone.

### <a id="my-a-cosa-serve-questa-guida">A cosa serve questa guida:</a>

Alla fine di questo tutorial avrai creato un ambiente in cui potrai eseguire
programmi AI accelerandoli con la tua scheda AMD (per esempio utilizzando
stable diffusion per creare immagini). Questa guida è espressamente rivolta
a linux perchè per il momento è il luogo migliore in cui utilizzare l'AI
con gpu AMD.

### <a id="my-a-cosa-non-serve-questa-guida">A cosa non serve questa guida:</a>

Qui non imparerai ad utilizzare i suddetti programmi e senza una conoscenza più
o meno avanzata di informatica e di linux potresti non capire alcuni passaggi.
Spiegherò solo quello che ritengo fondamentale e che sia estremamente facile da
capire, per maggiori informazioni, per esempio sul funzionamento dei programmi,
linkerò in apposite sezioni siti e altre guide che reputo utili. Un altra cosa
da sottolineare è che questa guida riguarda esclusivamente il funzionamento di
ROCm su linux e non su Windows, i passaggi qui utilizzati non funzioneranno su
Windows.

### <a id="my-prerequisiti">Prerequisiti:</a>

* Una scheda AMD (possibilmente una scheda appartenente alle seguenti generazioni: 6000(rdna2)/7000(rdna3)/9000(rdna4)). Il supporto per le APU è in forte sviluppo in questo momento (ROCm6.4.1) e in teoria sono supportare e ci sono anche risultati per quanto riguarda le performance. Per maggiori informazioni vedere la sezione link utili. **Questa guida presuppone l'utilizzo di sistemi con una singola scheda video discreta, sistemi con più gpu discrete non sono mai stati testati da me ma con accorgimenti dovrebbero funzionare. Nel caso basta aprire un Issue e discuterne.**
* Un ssd per installare linux. Si può procedere in 2 modi:
  * Ridimensionando il disco dove già è installato Windows.
  * Comprando un altro ssd (consiglio un tera, minimo 500 gb)
* Teoricamente è possibile utilizzare qualsiasi distribuzione linux ma i miei test sono stati fatti su [Fedora Linux](https://fedoraproject.org/), quindi se partite da 0 installate Fedora, nello specifico la versione KDE, altrimenti provate con la vostra distribuzione che state già utilizzando (non preoccupatevi, tutti i passaggi in questa guida non sono assolutamente pericolosi per il sistema operativo quindi non romperete la vostra installazione se utilizzate già linux). **In questa guida non si spiegherà come installare linux ma ci sono numerosissime guide anche in italiano su come farlo.**
* Conoscenza di Linux? In teoria non è necessaria perchè utilizzeremo pochi comandi molto semplici e autoesplicativi però ovviamente una conoscenza anche di base vi potrebbe aiutare
* Un po' di pazienza: purtroppo molti passaggi richiedono il download di molti file o altri tempi tecnici per installare software quindi preparatevi qualcosa da bere e da sgranocchiare!

### <a id="my-glossario-e-comandi-di-base">Glossario e comandi di base:</a>

Quanto segue è una sorta di spiegazione più o meno dettagliata di alcuni comandi e concetti presenti nella guida.

**Tutto quello che verrà detto in seguito non è preciso dal punto di vista tecnico perché semplificherò fino all'osso tutti i concetti!!!**

Il comando `cd` serve per navigare tra le cartelle: `cd [nome cartella]`, es: `cd llama.cpp` per entrare nella cartella mentre `cd ..` per andare nella cartella che contiene quella in cui ti trovi. Si può usare anche con il percorso completo della cartella `cd [percorso cartella]`, es: `cd /home/mario/llama.cpp`. Per avere il percorso completo di una cartella: tasto destro sulla cartella in questione e cliccare "copia posizione".

il comando `git clone` clona la così detta repository da internet per poterla utilizzare sul proprio pc mentre il comando `git pull` aggiorna la repository locale alla versione madre che utilizza lo sviluppatore. Le repositories non sono altro che un insieme di file in cui si trovano programmi, librerie, etc.

I comandi `cmake` e `make` sono fondamentali perchè compilano il programma per farlo funzionare sul tuo computer. In parole povere se questi comandi restituiscono errore durante la compilazione non potrai utilizzare il programma.

Il comando `dnf` serve ad installare pacchetti in Fedora.

Il comando [`distrobox`](https://distrobox.it/) serve a gestire i container in maniera rapida, automatizzando un sacco di passaggi lunghi e noiosi. Nello specifico i comandi più importanti sono: `distrobox enter [nome container]` per entrare nel container, `distrobox rm -f [nome container]` per rimuovere il container e `distrobox create -i [immagine del container] -n [nome container]` per creare il container.

Il comando [`conda`](https://docs.conda.io/projects/conda/en/latest/user-guide/getting-started.html) serve a gestire gli ambienti virtuali di python. I comandi principali sono: `conda create -n [nome ambiente] python=[versione]` per creare un ambiente, `conda activate [nome ambiente]` per attivate l'ambiente e `conda remove -n [nome ambiente] --all` per rimuovere un ambiente. In generale anche se non è consigliato i pacchetti si installano con `pip install` e non con `conda install`. Per maggiori informazioni ci sono decine di guide su internet con tutti i comandi più avanzati.

Saranno presenti spesso le sigle gfx con numeri a seguire: queste sigle rappresentano le famiglie di schede video. Nello specifico gfx1030=rx6000/rdna2, gfx1100=rx7000/rdna3, gfx1201=rx9070, gfx1200=rx9060.

### <a id="my-creazione-dell'ambiente-tramite-distrobox">Creazione dell'ambiente tramite distrobox:</a>

Prima di procedere con qualsiasi cosa apri il terminale per eseguire il
seguente comando che aggiornerà il sistema operativo e tutti i suoi programmi:

```
sudo dnf upgrade -y --refresh
```

Successivamente installiamo distrobox, il programma che ci permetterà di
gestire tutto quello che riguarda ROCm tramite i container ufficiali di AMD:

```
sudo dnf install -y distrobox
```

Creiamo un container. Per chi non sappia cosa sia potete immaginarlo come un
"mini sistema operativo" che utilizzeremo perchè conterrà tutte le librerie e
il software di ROCm. Questo approccio ha più vantaggi ma i principali sono: nel
caso di problemi o di un aggiornamento di ROCm basterà eliminare il container e
crearlo da capo per ritornare ad un ambiente identico a quello consigliato da
AMD; è possibile avere più versioni di ROCm differenti in sistemi differenti da
testare in caso di problemi con versioni specifiche; è possibile installare ROCm su qualsiasi distribuzione Linux senza dover per forza installare Ubuntu o quelle supportate; aumenta la riproducibilità, cioè seguendo questa guida alla lettera la possibilità che qualcosa non funzioni solo a te e non ad altri è zero, quindi al contrario se funziona per una persona funziona per tutti. Il comando per creare il
container è il seguente (per installare una differente versione di ROCm basta
cambiare il numero della versione, in questo caso 10.0.0 con quello che volete,
per esempio 6.3.3,):

ROCm: 10.0.0:
```
distrobox create -Y -i docker.io/rocm/dev-ubuntu-26.04:10.0.0-full -n rocm
```

ed entriamo nel container appena creato chiamato rocm:

```
distrobox enter rocm
```

Entriamo nel vivo del tutorial facendo un rapido setup del container appena
creato. Non spiegherò i singoli passaggi ma farò un breve riassunto:

* Aggiungiamo i repo conda
* Installiamo git, miniconda, cmake, ccache, ffmpeg, make, bash-completition

```
sudo apt update \
&& sudo apt install -y software-properties-common \
&& sudo add-apt-repository -y universe && sudo add-apt-repository -y multiverse \
&& curl -fsSL https://repo.anaconda.com/pkgs/misc/gpgkeys/anaconda.asc | gpg --dearmor | sudo tee /usr/share/keyrings/conda-archive-keyring.gpg > /dev/null \
&& echo "deb [arch=amd64 signed-by=/usr/share/keyrings/conda-archive-keyring.gpg] https://repo.anaconda.com/pkgs/misc/debrepo/conda stable main" | sudo tee /etc/apt/sources.list.d/conda.list \
&& sudo apt update \
&& sudo apt install -y git git-lfs ffmpeg conda bash-completion cmake make build-essential libnuma1
```

Fatto! Non ci resta altro che entrare nel dettaglio per configurazioni specifiche per ogni famiglia di schede video. Il passaggio successivo è quello di inserire alcuni parametri in un file chiamato .bashrc nella cartella con il vostro nome utente, detta cartella home. Per fare questo chiudiamo il terminale
usato fin'ora e apriamone uno nuovo ed eseguiamo il comando nano che
viene utilizzato per modificare file di testo:

```
nano .bashrc
```

Nel file appena aperto scorri fino in fondo e incolla quanto segue, questi valori indicano che vogliamo utilizzare esclusivamente la prima gpu del computer così da evitare di utilizzare quella integrata, se anch'essa è AMD, e aggiungere a PYTHONPATH e LD_LIBRARY_PATH librerie ROCm(cosa necessaria per utilizzare i nodi custom migraphx su ComfyUI e torch_migraphx):

```
export HIP_VISIBLE_DEVICES="0"
export ROCR_VISIBLE_DEVICES="0"
export OMP_DEFAULT_DEVICE="0"
export GPU_DEVICE_ORDINAL="0"
export PYTHONPATH=/opt/rocm/lib:$PYTHONPATH
export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH
```

Si possono inserire altri parametri che ho trovato utili nel migliorare l'usabilità di alcuni programmi, specialmente ComfyUI: ci tengo a precisare che sono parametri "personali" cioè impostati sulla base della mia esperienza sul mio pc, soprattutto quelli riguardanti PYTORCH_CUDA_ALLOC_CONF sono molto specifici e potrebbero non andare bene su ogni pc.

```
export HIP_VISIBLE_DEVICES="0"
export ROCR_VISIBLE_DEVICES="0"
export OMP_DEFAULT_DEVICE="0"
export GPU_DEVICE_ORDINAL="0"
export ROCBLAS_USE_HIPBLASLT=1
export ROCBLAS_USE_HIPBLASLT_BATCHED=1
export USE_HIPBLASLT_GROUPED_GEMM=1
export TORCH_BLAS_PREFER_HIPBLASLT=1
export PYTORCH_ALLOC_CONF=garbage_collection_threshold:0.4,max_split_size_mb:256
#export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTHONPATH=/opt/rocm/lib:$PYTHONPATH
export LD_LIBRARY_PATH=/opt/rocm/lib:$LD_LIBRARY_PATH
export TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL=1
export FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE"
#export FLASH_ATTENTION_TRITON_AMD_AUTOTUNE="TRUE"
export MIOPEN_FIND_MODE=2
export MIGRAPHX_MLIR_USE_SPECIFIC_OPS="attention"
export OPTIMIZE_FOR_SPEED=1
export ORT_MIGRAPHX_DUMP_MODEL_OPS=1
#export ORT_MIGRAPHX_EXHAUSTIVE_TUNE=1
export ORT_MIGRAPHX_FP8_ENABLE=1
export ORT_MIGRAPHX_SAVE_COMPILED_MODEL=1
export ORT_MIGRAPHX_LOAD_COMPILED_MODEL=1
export ORT_MIGRAPHX_MODEL_CACHE_PATH="$HOME/.cache/migraphx"
export ORT_MIGRAPHX_MODEL_PATH="$HOME/.cache/migraphx"
export ORT_MIGRAPHX_SAVE_COMPILED_PATH="$HOME/.cache/migraphx"
export ORT_MIGRAPHX_LOAD_COMPILED_PATH="$HOME/.cache/migraphx"
```

Se avete anche schede Nvidia in teoria bisognerebbe "mascherarla" rendendola invisibile ai programmi. La procedura è documentata ma non è mai stata testata da me. Se vi trovate in una situazione in cui i programmi tentano di usare la scheda Nvidia anzichè quella AMD aprite un Issue.

Bisogna inserire un ulteriore parametro che però cambia in base alla
scheda video che si vuole utilizzare:

* Se si utilizza una 6000/rdna2:

```
export HSA_OVERRIDE_GFX_VERSION=10.3.0
```

* Se si utilizza una 7000/rdna3:

```
export HSA_OVERRIDE_GFX_VERSION=11.0.0
```

Una volta inseriti per chiudere e salvare il file basta cliccare ctrl+c e successivamente premere s ed infine invio, come suggerito in basso dal programma stesso.

Se si utilizza una 9000/rdna4 e una versione di ROCm inferiore alla 7 c'è da fare un altro passaggio perchè purtroppo, la libreria rocWMMA non funziona quindi è necessario installarla a mano.

Entriamo nel container rocm:

```
distrobox enter rocm
```

E installiamo la libreria

* Se si utilizza una 9070:

```
git clone https://github.com/ROCm/rocWMMA.git \
&& cd rocWMMA \
&& CC=/opt/rocm/bin/amdclang CXX=/opt/rocm/bin/amdclang++ cmake -B build . -DROCWMMA_BUILD_TESTS=OFF -DROCWMMA_BUILD_SAMPLES=OFF -DGPU_TARGETS=gfx1201 \
&& cd build \
&& sudo make install
```

* Se si utilizza una 9060:

```
git clone https://github.com/ROCm/rocWMMA.git \
&& cd rocWMMA \
&& CC=/opt/rocm/bin/amdclang CXX=/opt/rocm/bin/amdclang++ cmake -B build . -DROCWMMA_BUILD_TESTS=OFF -DROCWMMA_BUILD_SAMPLES=OFF -DGPU_TARGETS=gfx1200 \
&& cd build \
&& sudo make install
```

Et voilà! Abbiamo finito, la "difficilissa" installazione di ROCm.

### <a id="my-setup-pytorch-nel-container">Setup di pytorch nel container:</a>

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell-ambiente-tramite-distrobox)

Pytorch è necessario in alcuni ambiti, principalmente per quanto riguarda la creazione di immagini e quando si lavora con l'audio, ed è effettivamente il vero "punto debole" di AMD, perché c'è sempre la possibilità che qualcosa non funzioni per bene e che si è costretti a provare svariate versioni fino a quando non si trova quella giusta con la possibilità che un aggiornamento al programma in uso ti rimetta di nuovo alla ricerca di versioni funzionanti. Ultimamente la situazione è migliorata tantissimo quindi sono fiducioso che se seguirai questi passi per installare pytorch non avrai problemi e tutto funzionerà al primo colpo.

Apriamo un terminale e iniziamo entrando nel container:

```
distrobox enter rocm
```

In seguito creiamo quello che viene definito un ambiente virtuale con miniconda. Funziona un po' come un container ma molto più specifico perchè riguarda i pacchetti di python. L'ambiente virtuale ci permette, in caso di problemi, di eliminare l'ambiente e di ricrearne un altro in pochissimo tempo e di utilizzare più versioni di python diverse e con diverse versioni dei pacchetti. Così facendo potremo avere un ambiente specifico per ogni applicazione che funziona sempre e magari crearne di nuovi mano a mano più aggiornati per provare nuove funzioni senza modificare quello funzionante. Ma basta chiacchiere e creamo un ambiente virtuale chiamato py312 con python 3.12 installato:

```
conda create -y -n py312 python=3.12
```

Ed attiviamolo:

```
conda activate py312
```

Fatto ciò installiamo pytorch. Potete visitare il [sito ufficiale](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/pytorch/install.html?fam=all&os=linux&pytorch-ver=2.12.0&i=pip&w=compute) di AMD per avere il comando che vi fa comodo se stato utilizzando la versione 10.0.0. Bisogna inserire la gpu che si sta utilizzando.

Installiamo triton:
```
pip install https://stable.repo.amd.com/rocm/pytorch/whl-next/triton/triton-3.8.0%2Bgit4cff872c.rocm10.0.0-cp312-cp312-linux_x86_64.whl
```

Finito! Ora non resta che installare i vari programmi oppure, se si è capaci o si ha voglia di sperimentare, è possibile utilizzare direttamente la libreria transformers di Hugging Face in un programma python scritto da voi e accelerare i modelli con la gpu.

**Il resto della guida presuppone l'utilizzo di un generico ambiente virtuale denominato py312, nel caso di nomi diversi, per esempio se si desidera creare ambienti diversi per diverse applicazioni, bisogna sostituire py312 con il nome del vostro ambiente virtuale!!!**

### <a id="my-utilizzo-di-un-generico-programma">Utilizzo di un generico programma:</a>

Molti programmi che consiglio e che spiegherò come installare seguiranno questo workflow:

* `git clone` la repository su github corrispondente per scaricare il programma in una nuova cartella.
* `distrobox enter rocm` per entrare nel container.
* Eseguire le varie procedure per installare tutte le librerie e pacchetti necessarie al funzionamento del programma o compilarlo.
* Eseguire il comando corrispondente per avviare il programma.

Una volta fatta l'installazione ed averlo testato per vedere se tutto funziona avviarlo le successive volte presuppone questi comandi:

* navigare con il gestore file fino a raggiungere la cartella contenente il programma.
* Aprire il terminale in quella cartella: tasto destro e clicca "apri terminale qui"
* `distrobox enter rocm` per entrare nel container ed eventualmente attivare l'ambiente python.
* Eseguire il comando corrispondente per avviare il programma.

Per quanto riguarda l'ambiente virtuale di python il consiglio è di creare sempre ambienti virtuali separati per ogni programma da utilizzare (Llama-factory, axolotl, ecc.).

Questa è tutto. E no, non sto scherzando. Questa è la "gigantesca difficoltà nell'utilizzare gpu AMD" che si sente molto parlare su internet. Nella pratica è vero che AMD sbaglia su diverse cose (come verrà aggiunto in seguito, negli elenchi delle librerie non funzionanti) ma il grosso punto debole che rende difficile l'utilizzo di gpu AMD è la mancanza di guide online, contro la valanga di guide per schede Nvidia.

### <a id="my-llamacpp">Llamacpp</a>

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell-ambiente-tramite-distrobox)

Aprire il terminale ed eseguire i seguenti comandi, verrà creata la cartella llama.cpp:

```
git clone https://github.com/ggml-org/llama.cpp.git \
&& cd llama.cpp
```

Entriamo nel container rocm:

```
distrobox enter rocm
```

Adesso bisogna compilarlo, nello specifico (potrebbero apparire scritte di avviso riguardo la compilazione ma si possono ignorare tutti. L'unico avviso importante è quello di errore in caso di problemi che verrà riportato al completamento della compilazione):

* Se si utilizza una 6000/rdna2:

```
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -S . -B build -DGGML_HIP=ON -DGPU_TARGETS=gfx1030 -DCMAKE_BUILD_TYPE=Release \
  && cmake --build build --config Release -- -j$(nproc)
```

* Se si utilizza una 7000/rdna3

```
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -S . -B build -DGGML_HIP=ON -DGGML_HIP_ROCWMMA_FATTN=ON -DGPU_TARGETS=gfx1100 -DCMAKE_BUILD_TYPE=Release \
  && cmake --build build --config Release -- -j$(nproc)
```

* Se si utilizza una 9070

```
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -S . -B build -DGGML_HIP=ON -DGGML_HIP_ROCWMMA_FATTN=ON -DGPU_TARGETS=gfx1201 -DGGML_HIP_FORCE_ROCWMMA_FATTN_GFX12=ON -DCMAKE_BUILD_TYPE=Release \
  && cmake --build build --config Release -- -j$(nproc)
```

* Se si utilizza una 9060

```
HIPCXX="$(hipconfig -l)/clang" HIP_PATH="$(hipconfig -R)" \
  cmake -S . -B build -DGGML_HIP=ON -DGGML_HIP_ROCWMMA_FATTN=ON -DGPU_TARGETS=gfx1200 -DGGML_HIP_FORCE_ROCWMMA_FATTN_GFX12=ON -DCMAKE_BUILD_TYPE=Release \
  && cmake --build build --config Release -- -j$(nproc)
```

Per aggiornare llama.cpp eseguire i seguenti comandi con un terminale aperto nella cartella llama.cpp:

```
git pull \
&& rm -r build
```

E ripetere le istruzioni per compilare il codice.

### <a id="my-koboldcpp">Koboldcpp</a>

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell-ambiente-tramite-distrobox)

Aprire il terminale ed eseguire i seguenti comandi, verrà creata la cartella koboldcpp:

```
git clone https://github.com/LostRuins/koboldcpp.git \
&& cd koboldcpp
```

Entriamo nel container rocm:

```
distrobox enter rocm
```

Adesso bisogna compilarlo, nello specifico (potrebbero apparire scritte di avviso riguardo la compilazione ma si possono ignorare tutti. L'unico avviso importante è quello di errore in caso di problemi che verrà riportato al completamento della compilazione):

* Se si utilizza una 6000/rdna2:

```
make LLAMA_HIPBLAS=1 GPU_TARGETS=gfx1030 -j$(nproc)
```

* Se si utilizza una 7000/rdna3:

```
make LLAMA_HIPBLAS=1 GPU_TARGETS=gfx1100 -j$(nproc)
```

* Se si utilizza una 9070:

```
make LLAMA_HIPBLAS=1 GGML_HIP_ROCWMMA_FATTN=1 GPU_TARGETS=gfx1201 -j$(nproc)
```

* Se si utilizza una 9060:

```
make LLAMA_HIPBLAS=1 GGML_HIP_ROCWMMA_FATTN=1 GPU_TARGETS=gfx1200-j$(nproc)
```

Installiamo alcuni pacchetti (in caso di aggiornamento non è necessario ripetere questo passaggio ma solo quelli precedenti):

```
sudo dnf install -y python3.12-tkinter python3.12-pip \
&& pip3.12 install --no-input customtkinter
```

Infine per lanciare kobolcpp:

```
python3.12 koboldcpp.py
```

Per aggiornare koboldcpp eseguire i seguenti comandi con un terminale aperto nella cartella koboldcpp:

```
git pull \
&& make clean
```

E ripetere le istruzioni per compilare il codice.

### <a id="my-vllm">vllm</a>

TODO

### <a id="my-comfyui">Comfyui</a>

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell'ambiente-tramite-distrobox)

* [Setup di pytorch nel container](#my-setup-pytorch-nel-container)

Cloniamo la repository da Github, verrà creata la cartella ComfyUI:

```
git clone https://github.com/comfyanonymous/ComfyUI.git
```

Navigiamo nella cartella:

```
cd ComfyUI
```

Entriamo nel container rocm e attiviamo l'ambiente virtuale creato prima con pytorch installato. La guida mostra i comandi con il generico ambiente virtuale py312 (quello creato durante l'installazione di PyTorch) ma consiglio di creare specifici ambienti virtuali per ogni programma:

```
# Da eseguire in ordine uno alla volta

# Ovviamente entriamo nel container rocm
distrobox enter rocm

# e attiviamo l'ambiente virtuale py312
conda activate py312

# Installiamo le dipendenze
pip install -r requirements.txt
```

Per eseguire ComfyUI:

```
python main.py
```

È possibile utilizzare flash-attention per un consumo ridotto di vram utilizzando `--use-flash-attention` installato in [questo modo](#my-flashattention) ma è ancora in fase sperimentale.

Per aggiornare ComfyUI eseguire il seguente comando con un terminale aperto nella cartella ComfyUI:

```
git pull
```

E ripetere i comandi riguardo l'installazione.

### <a id="my-swarmui">SwarmUI</a>

TODO

### <a id="my-wan2gp">Wan2GP</a>

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell'ambiente-tramite-distrobox)

* [Setup di pytorch nel container](#my-setup-pytorch-nel-container)

Cloniamo la repository da Github, verrà creata la cartella Wan2GP:

```
git clone https://github.com/deepbeepmeep/Wan2GP
```

Navigiamo nella cartella:

```
cd Wan2GP
```

Entriamo nel container rocm e attiviamo l'ambiente virtuale creato prima con pytorch installato. La guida mostra i comandi con il generico ambiente virtuale py312 (quello creato durante l'installazione di PyTorch) ma consiglio di creare specifici ambienti virtuali per ogni programma:

```
# Da eseguire in ordine uno alla volta

# Ovviamente entriamo nel container rocm
distrobox enter rocm

# e attiviamo l'ambiente virtuale py312
conda activate py312

# Installiamo le dipendenze
pip install -r requirements.txt
```

Per eseguire Wan2GP:

```
python wgp.py
```

Per aggiornare Wan2GP eseguire il seguente comando con un terminale aperto nella cartella Wan2GP:

```
git pull
```

E ripetere i comandi riguardo l'installazione.

### <a id="my-bitsandbytes">Bitsandbytes</a>

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell'ambiente-tramite-distrobox)

* [Setup di pytorch nel container](#my-setup-pytorch-nel-container)

**Prerequisiti:**

* La versione di pytorch installata deve coincidere con la versione di ROCm installata.

Procediamo con la clonazione della repository ma da un ramo specifico dove è abilitato il supporto alle gpu AMD, sulla carta solo alcune schede sono supportate (gfx90a e gfx1100) ma un tentativo anche con gfx1030 lo consiglio caldamente. Una guida ufficiale è presente a [questo link](https://huggingface.co/docs/bitsandbytes/main/en/installation#multi-backend) direttamente sul sito di Hugging Face ma la modificherò leggermente per essere più chiara. I comandi sono i seguenti:

```
git clone --recurse https://github.com/ROCm/bitsandbytes.git \
&& cd bitsandbytes \
&& git checkout rocm_enabled
```

Entriamo nel container rocm e attiviamo l'ambiente virtuale creato prima con pytorch installato:

```
# Da eseguire in ordine uno alla volta

# Ovviamente entriamo nel container rocm
distrobox enter rocm

# Attiviamo l'ambiente virtuale py312
conda activate py312
```

Adesso bisogna compilarlo, nello specifico (potrebbero apparire scritte di avviso riguardo la compilazione ma si possono ignorare tutti. L'unico avviso importante è quello di errore in caso di problemi che verrà riportato al completamento della compilazione):

* Se si utilizza una 6000/rdna2:

```
cmake -DCOMPUTE_BACKEND=hip -DBNB_ROCM_ARCH="gfx1030" -S .
```

* Se si utilizza una 7000/rdna3:

```
cmake -DCOMPUTE_BACKEND=hip -DBNB_ROCM_ARCH="gfx1100" -S .
```

* Se si utilizza una 9070:

```
cmake -DCOMPUTE_BACKEND=hip -DBNB_ROCM_ARCH="gfx1201" -S .
```

* Se si utilizza una 9060:

```
cmake -DCOMPUTE_BACKEND=hip -DBNB_ROCM_ARCH="gfx1200" -S .
```

Successivamente eseguire:

```
make -j$(nproc) \
&& pip install .
```

Per aggiornare la libreria purtroppo è necessario eliminare la cartella e ripetere la procedura da capo.

### <a id="my-autoawq">AutoAWQ</a>

**Non testato su ROCm 7.0**

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell-ambiente-tramite-distrobox)

* [Setup di pytorch nel container](#my-setup-pytorch-nel-container)

```
# Da eseguire in ordine uno alla volta

# Ovviamente entriamo nel container rocm
distrobox enter rocm

# E attiviamo l'ambiente virtuale py312
conda activate py312

# Infine installiamo il pacchetto
pip install autoawq
```

### <a id="my-gptqmodel">GPTQModel</a>

**Non testato su ROCm 7.0**

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell-ambiente-tramite-distrobox)

* [Setup di pytorch nel container](#my-setup-pytorch-nel-container)

```
# Da eseguire in ordine uno alla volta

# Ovviamente entriamo nel container rocm
distrobox enter rocm

# E attiviamo l'ambiente virtuale py312
conda activate py312

# Infine installiamo il pacchetto
pip install gptqmodel --no-build-isolation
```

### <a id="my-hqq">HQQ</a>

**Non testato su ROCm 7.0**

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell-ambiente-tramite-distrobox)

* [Setup di pytorch nel container](#my-setup-pytorch-nel-container)

```
# Da eseguire in ordine uno alla volta

# Ovviamente entriamo nel container rocm
distrobox enter rocm

# E attiviamo l'ambiente virtuale py312
conda activate py312

# Infine installiamo il pacchetto
pip install hqq
```

### <a id="my-compressed-tensors">compressed-tensors</a>

**Non testato su ROCm 7.0**

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell-ambiente-tramite-distrobox)

* [Setup di pytorch nel container](#my-setup-pytorch-nel-container)

```
# Da eseguire in ordine uno alla volta

# Ovviamente entriamo nel container rocm
distrobox enter rocm

# E attiviamo l'ambiente virtuale py312
conda activate py312

# Infine installiamo il pacchetto
pip install compressed-tensors
```

### <a id="my-fbgemm">FBGEMM</a>

TODO

### <a id="my-torchao">torchao</a>

TODO

### <a id="my-exllamav2">ExLlamaV2</a>

TODO

### <a id="my-mlc">MLC</a>

TODO

### <a id="my-llm-compressor">llm-compressor</a>

TODO

### <a id="my-onnxruntime">ONNX Runtime</a>

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell-ambiente-tramite-distrobox)

* [Setup di pytorch nel container](#my-setup-pytorch-nel-container)

**Dalla versione di ROCm 7.0 l'execution provider non sarà più ROCm ma MIGraphX**

Installiamo il pacchetto direttamente dalla repository ufficiale di AMD:

```
# Da eseguire in ordine uno alla volta

# Ovviamente entriamo nel container rocm
distrobox enter rocm

# E attiviamo l'ambiente virtuale py312
conda activate py312
```

* ROCm 10.0.0:
```
pip install https://rocm.frameworks.amd.com/whl-multi-arch/migraphx/migraphx-2.16.0%2Brocm10.0.0.0-cp312-none-manylinux_2_28_x86_64.whl https://rocm.frameworks.amd.com/whl-multi-arch/onnxruntime-migraphx/onnxruntime_migraphx-1.23.2%2Brocm10.0.0.0-cp312-cp312-manylinux_2_27_x86_64.manylinux_2_28_x86_64.whl
```
### <a id="my-tensorflow">Tensorflow</a>

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell-ambiente-tramite-distrobox)

* [Setup di pytorch nel container](#my-setup-pytorch-nel-container)

Installiamo il pacchetto direttamente dalla repository ufficiale di AMD:

```
# Da eseguire in ordine uno alla volta

# Ovviamente entriamo nel container rocm
distrobox enter rocm

# E attiviamo l'ambiente virtuale py312
conda activate py312
```

* ROCm 10.0.0:
```
pip install https://rocm.frameworks.amd.com/whl-multi-arch/tensorflow-rocm/tensorflow_rocm-2.22.0%2Brocm10.0.0-cp312-cp312-linux_x86_64.whl
```

### <a id="my-jax">JAX</a>

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell-ambiente-tramite-distrobox)

* [Setup di pytorch nel container](#my-setup-pytorch-nel-container)

Seguire i passi sul [sito ufficiale](https://rocm.docs.amd.com/projects/ai-ecosystem/en/latest/frameworks/jax/install.html?fam=all&os=linux&jax-ver=0.10.0&i=pip&w=compute)

### <a id="my-ctranslate2">CTranslate2</a>

TODO

### <a id="my-flashattention">Flash Attention SPERIMENTALE</a>

**Presuppone che tu abbia seguito**:

* [Creazione dell'ambiente tramite distrobox](#my-creazione-dell-ambiente-tramite-distrobox)

* [Setup di pytorch nel container](#my-setup-pytorch-nel-container)

Per ROCm 10.0.0:

```
# Da eseguire in ordine uno alla volta

# Ovviamente entriamo nel container rocm
distrobox enter rocm

# E attiviamo l'ambiente virtuale py312
conda activate py312
```

```
git clone https://github.com/Dao-AILab/flash-attention.git \
&& cd flash-attention/ \
&& FLASH_ATTENTION_TRITON_AMD_ENABLE="TRUE" python setup.py install
```

### <a id="my-xformers">xformers</a>

**Non testato su ROCm 7.0**

Questa libraria è semplicemente non funzionante su RDNA perchè utilizza composable_kernel. Per colpa della mancanza di questa libreria non funziona Unsloth e Nvidia ha un vantaggio nella generazione di immagini. Sarebbe accettabile se la libreria fosse vecchia di un paio di mesi o un anno ma sono 3 anni che questa barzelletta va avanti. Riporterò di seguito alcuni link significativi:

<https://github.com/ROCm/xformers/issues/9>

<https://github.com/ROCm/composable_kernel/issues/1171>

<https://github.com/ROCm/composable_kernel/issues/1434>

<https://github.com/ROCm/xformers/issues/17>

<https://github.com/ROCm/composable_kernel/issues/1958>

### <a id="my-llama-factory">Llama-factory</a>

TODO

### <a id="my-axolotl">axolotl</a>

TODO

### <a id="my-lightning">lightning</a>

TODO

### <a id="my-torchtune">torchtune</a>

TODO

### <a id="my-unsloth">Unsloth</a>

TODO

### <a id="my-link-utili">Link utili</a>

<https://llm-tracker.info/howto/AMD-GPUs>: La guida che ha inspirato questa opera.

<https://initialxy.com/lesson/2025/02/15/fine-tuning-mistral-small>: Fine-tuning di un modello con una scheda AMD.

<https://github.com/ROCm/TheRock>: Il progetto di AMD per creare un sistema automatico per la compilazione di tutte le librerie. Da tenere d'occhio perchè fornisce molte informazioni utili soprattutto per tutto quello che non è ufficialmente supportato.

<https://rocm.docs.amd.com/en/latest/index.html>: Documentazione ufficiale di ROCm. Molto utile in alcuni casi. Utili anche i vari blog che spiegano come utilizzare le schede AMD in alcuni contesti.

<https://hub.docker.com/u/rocm>: I docker ROCm ufficiali di AMD. Credo che sia il modo migliore e più affidabile di usare software ROCm ma sono molto specifici quindi non sempre si trova quello che si vuole.

<https://repo.radeon.com/>: La repository ufficiale di AMD

<https://repo.radeon.com/rocm/manylinux/>: La parte di repository di AMD interessante. Selezionando la versione è possibile trovare i pacchetti python ufficiali.
