# AI-RUNBOOK: local coding agent valmiiksi ja ajoon

Tämä tiedosto on toiselle tekoälylle. Tee vaiheet järjestyksessä. Älä hyppää tarkistusten yli. Älä käytä `python -m requirements_orchestrator`. Taskit tehdään suoraan `requirements`-kansioon.

Tavoite: koneella on toimiva ympäristö, profiili, task-JSON:t, ja `python main.py` on ajettu vähintään yhdelle taskille.

---

## 0. Kerää nämä tiedot ennen komentoja

Kysy tai päättele. Älä arvaa polkuja.

| Muuttuja | Merkitys | Esimerkki |
|---|---|---|
| `AGENT_ROOT` | `local-coding-agent`-kansion absoluuttinen polku | `C:\Users\nimi\Desktop\local-coding-agent` |
| `WORKSPACE_ROOT` | Tuotekoodin kansio, jota agentti muokkaa | `C:\Users\nimi\Desktop\oma-projekti` |
| `PROFILE` | Profiilitiedoston nimi ilman `.json` | `oma-projekti` |
| `PREFIX` | Task-id:iden etuliite, 2–12 isoa merkkiä | `OMA` |
| `MODEL` | Ollama-mallin tarkka nimi | `qwen3:8b` |
| `MODE` | `new` = uusi projekti, `living-graph-replay` = Living Graph alusta, `living-graph-existing` = aja olemassa olevaa Living Graphia | `new` |

Säännöt:

- `AGENT_ROOT` ja `WORKSPACE_ROOT` ovat eri kansioita.
- JSON-poluissa käytetään tuplabackslashia: `C:\\Users\\nimi\\Desktop\\oma-projekti`.
- Kaikki komennot ajetaan PowerShellissä.
- `LOCAL_AGENT_PROFILE` pitää asettaa **samassa** PowerShell-ikkunassa kuin `python main.py`.
- Älä käytä polkuja `C:\Users\santt\...`, ellei tämä kone oikeasti ole se kone.

Jos `MODE` puuttuu, käytä `new`.

---

## 1. Tarkista että perusohjelmat löytyvät

Aja:

```powershell
python --version
git --version
ollama list
```

Hyväksy vain jos:

- Python on 3.11 tai uudempi
- Git löytyy
- `ollama list` toimii

Jos Ollama ei vastaa, käynnistä Ollama ja aja `ollama list` uudelleen. Jos `MODEL` puuttuu listasta:

```powershell
ollama pull qwen3:8b
```

Jos Git-nimi puuttuu:

```powershell
git config --global user.name
git config --global user.email
```

Jos jompikumpi on tyhjä, pysähdy ja pyydä käyttäjältä nimi ja sähköposti. Älä keksi niitä.

---

## 2. Asenna agentin Python-paketit

```powershell
cd AGENT_ROOT
python -m pip install --upgrade pip
python -m pip install ollama pytest fastmcp jsonschema tree-sitter tree-sitter-python networkx coverage
```

Tarkista:

```powershell
python -c "import ollama, pytest, fastmcp, jsonschema; print('agent packages ok')"
```

Jos workspace tarvitsee omia paketteja, asenna ne `WORKSPACE_ROOT`-kansiossa. Living Graph:

```powershell
cd WORKSPACE_ROOT
python -m pip install -e ".[dev]"
```

---

## 3. Valmistele workspace

### MODE = new

Jos kansiota ei ole:

```powershell
mkdir WORKSPACE_ROOT
cd WORKSPACE_ROOT
git init
```

Jos kansio on mutta ei git-repo:

```powershell
cd WORKSPACE_ROOT
git init
```

Tarkista:

```powershell
cd WORKSPACE_ROOT
git status
```

Työpuun pitää olla puhdas ennen ajoa. Jos siellä on committoimattomia muutoksia, pysähdy ja kysy käyttäjältä. Älä tee `git reset --hard`, `git clean` tai `git checkout` ilman lupaa.

### MODE = living-graph-replay

Tämä rakentaa Living Graphin alusta. Nykyinen valmis workspace ei kelpaa.

1. Varmista että `WORKSPACE_ROOT` on `living-3d-graph`.
2. Aja:

```powershell
cd WORKSPACE_ROOT
git status
git log --oneline -3
```

3. Jos käyttäjä on hyväksynyt alkutilaan palautuksen:

```powershell
cd WORKSPACE_ROOT
git checkout a93105d
```

4. Poista vain state-tiedostot, älä task-JSONeja:

```powershell
cd AGENT_ROOT
Remove-Item requirements\living-graph\*.state.json
```

Jos `a93105d` puuttuu, pysähdy. Älä aja GRAPH-001 valmiiseen puuhun.

### MODE = living-graph-existing

Käytä olemassa olevaa `projects\living-graph.json`-profiilia. Korjaa vain polut. Älä poista state-tiedostoja. Aja vain taskeja, jotka eivät ole `DONE`, tai kerro käyttäjälle että kaikki GRAPH-taskit ovat jo valmiita.

---

## 4. Luo tai korjaa profiili

Profiili: `AGENT_ROOT\projects\PROFILE.json`

Jos `MODE` on Living Graph, muokkaa `projects\living-graph.json`:

- `workspaceRoot` = tämän koneen `living-3d-graph`
- `requirementsDir` = tämän koneen `AGENT_ROOT\requirements\living-graph`
- `autoPush` = `false`

Jos `MODE` on `new`, luo tiedosto tällä sisällöllä. Korvaa isot kirjaimet oikeilla arvoilla.

```json
{
  "name": "PROJECT_NAME",
  "projectName": "PROJECT_NAME",
  "workspaceRoot": "WORKSPACE_ROOT_JSON",
  "requirementsDir": "REQUIREMENTS_DIR_JSON",
  "taskPrefix": "PREFIX",
  "defaultModel": "MODEL",
  "defaultFromId": "PREFIX-001",
  "defaultToId": "PREFIX-001",
  "autoPush": false,
  "implementationPrefixes": [
    "src/",
    "tests/",
    "docs/"
  ],
  "readFileAllowedPrefixes": [
    "src/",
    "tests/",
    "docs/"
  ],
  "readFileAllowedSuffixes": [
    ".py",
    ".robot",
    ".resource",
    ".json",
    ".md",
    ".txt",
    ".toml",
    ".html",
    ".js",
    ".css"
  ],
  "legacyPrefixes": [],
  "promptGuidance": "Implement exactly the active PREFIX subtask. Keep fixtures tiny and do not add UI unless the active task requires it.",
  "taskPromptGuidance": [],
  "knowledgePacks": []
}
```

Tarkista JSON:

```powershell
cd AGENT_ROOT
python -c "import json, pathlib; p=pathlib.Path(r'projects/PROFILE.json'); d=json.loads(p.read_text(encoding='utf-8')); print(d['workspaceRoot']); print(d['requirementsDir']); print(pathlib.Path(d['workspaceRoot']).is_dir()); print(pathlib.Path(d['requirementsDir']).exists())"
```

`workspaceRoot` pitää olla olemassa oleva kansio. `requirementsDir` luodaan seuraavassa vaiheessa, jos sitä ei ole.

---

## 5. Luo requirements-kansio ja task-JSON:t

Älä käytä määrittely-CLI:tä.

```powershell
mkdir AGENT_ROOT\requirements\PROFILE
```

Jokainen task on oma tiedosto:

```text
requirements\PROFILE\PREFIX-001.json
requirements\PROFILE\PREFIX-002.json
```

Älä luo `PREFIX-001.state.json`. Agentti kirjoittaa state-tiedostot itse.

### Jos task-JSON:t ovat jo kansiossa

Älä kirjoita niitä uusiksi. Tarkista ne kohdan 6 säännöillä.

### Jos taskeja ei ole

Luo vähintään `PREFIX-001.json`. Käytä tätä runkoa. Vaihda nimet projektiin.

```json
{
  "id": "PREFIX-001",
  "type": "task",
  "summary": "Create the package skeleton",
  "dependsOn": [],
  "description": "Create an importable Python package and a smoke test.",
  "scope": [
    "Create src/PACKAGE/__init__.py with __version__",
    "Create tests/test_package.py"
  ],
  "acceptanceCriteria": "PACKAGE.__version__ is a non-empty string and pytest passes.",
  "constraints": [
    "Do not implement business logic in this task.",
    "Do not add UI code."
  ],
  "verification": [
    "python -m pytest tests/test_package.py -q"
  ],
  "subtasks": [
    {
      "id": "PREFIX-001.1",
      "title": "Create the importable package",
      "summary": "Package skeleton only. Expose __version__.",
      "readLegacy": false,
      "targetArtifacts": {
        "module": "src/PACKAGE/__init__.py",
        "test": "tests/test_package.py",
        "function": "__version__"
      },
      "scope": [
        "Create src/PACKAGE/__init__.py",
        "Set __version__ to 0.1.0",
        "Create tests/test_package.py"
      ],
      "verification": [
        "python -m pytest tests/test_package.py -q"
      ],
      "instructions": [
        "Write the failing test first.",
        "Implement only src/PACKAGE/__init__.py.",
        "Run python -m pytest tests/test_package.py -q."
      ],
      "dataExamples": [
        {
          "required": ["__version__", "0.1.0"]
        }
      ]
    }
  ]
}
```

Jos myöhempi subtask toteuttaa funktion, `dataExamples` pitää olla ajettavia objekteja:

```json
"targetArtifacts": {
  "module": "src/PACKAGE/config.py",
  "test": "tests/test_config.py",
  "function": "default_config"
},
"dataExamples": [
  {
    "input": {},
    "output": {
      "compact_threshold": 0.6
    }
  }
]
```

Kielletyt `dataExamples`:

```json
"dataExamples": [
  "Fixture: def open_session(): connect().",
  "Expected edge: open_session -> connect."
]
```

Mallitiedostot repossa:

- Rakenne: `requirements\living-graph\GRAPH-001.json`
- Orakkelikelpoinen `dataExamples`: `requirements\context-management\CTX-001.json`

Jos käyttäjä pyytää luonnostelemaan taskit ideasta, kirjoita JSON itse näiden sääntöjen mukaan. Älä jätä merkkijono-`dataExamples`-kenttiä.

---

## 6. Tarkista jokainen task-JSON ennen ajoa

Aja tämä tarkistus jokaiselle `requirements\PROFILE\PREFIX-*.json`-tiedostolle. Ohita `.state.json`.

Pakolliset ehdot:

1. Tiedostonimi on `id` + `.json`.
2. `id` on `PREFIX-001`, `PREFIX-002`, … kolmella numerolla.
3. `type` on `"task"`.
4. `dependsOn` viittaa vain aiempiin taskeihin.
5. `constraints` sisältää vähintään yhden kielteisen säännön: `Do not`, `must not`, `never`, `avoid`, `without` tai `only`.
6. Jokaisessa subtaskissa on `id`, `title`, `summary`, `readLegacy`, `targetArtifacts`, `scope`, `verification`, `instructions`.
7. Subtask-id:t ovat `PREFIX-001.1`, `PREFIX-001.2`, … järjestyksessä.
8. `targetArtifacts`-polut ovat suhteellisia ja alkavat profiilin `implementationPrefixes`-kansiolla.
9. `verification`-komento alkaa tuetulla ajurilla, yleensä `python`.
10. `verification` nimeää subtaskin testitiedoston tai käyttää `-k` / `::`.
11. Jos kaksi subtaskia käyttää samaa testitiedostoa, komennot eivät saa olla identtiset; kummallakin on oma selector.
12. `readLegacy: false` ja ei `legacySymbols`.
13. `dataExamples`, jos annettu, on lista objekteja. Funktio-orakkelia varten objektissa on kutsun argumentit ja odotettu tulos, tai `input` + `output`.
14. JSON on validia. Ei kommentteja, ei trailing commoja.

JSON-validointi:

```powershell
cd AGENT_ROOT
python -c "import json, pathlib; d=pathlib.Path(r'requirements/PROFILE');
files=sorted(p for p in d.glob('PREFIX-*.json') if not p.name.endswith('.state.json'));
print('tasks', [p.name for p in files]);
[json.loads(p.read_text(encoding='utf-8')) for p in files];
print('json ok')"
```

Jos jokin ehto rikkoutuu, korjaa JSON ennen ajoa.

---

## 7. Lataa profiili

```powershell
cd AGENT_ROOT
$env:LOCAL_AGENT_PROFILE = "PROFILE"
python -c "from tools import _tasks; print(sorted(_tasks.load_task_definitions()))"
```

Hyväksy vain jos tulosteessa on tämän projektin id:t, esim. `PREFIX-001`.

Hylkää ja korjaa, jos:

- tulosteessa on `HEAT-...`
- tulee `Local agent profile not found`
- tulee polkuvirhe
- lista on tyhjä

Älä aja `python main.py` ennen kuin tämä komento onnistuu.

Living Graphilla profiilin nimi on `living-graph` ja id:t ovat `GRAPH-001` …

---

## 8. Aja local coding agent

Aja ensin vain ensimmäinen task. Älä käynnistä koko väliä ensimmäisellä kerralla.

```powershell
cd AGENT_ROOT
$env:LOCAL_AGENT_PROFILE = "PROFILE"
python main.py --model MODEL --from PREFIX-001 --to PREFIX-001 --no-auto-push
```

Living Graph -replay:

```powershell
cd AGENT_ROOT
$env:LOCAL_AGENT_PROFILE = "living-graph"
python main.py --model qwen3:8b --from GRAPH-001 --to GRAPH-001 --no-auto-push
```

Jos Ollama kaatuu muistiin:

```powershell
python main.py --model MODEL --num-ctx 8192 --from PREFIX-001 --to PREFIX-001 --no-auto-push
```

Ajo voi kestää pitkään. Älä keskeytä sitä, ellei se ole jumissa ilman uutta tulostetta hyvin pitkään. Älä käynnistä toista `main.py`-ajoa samaan workspaceen samaan aikaan.

Onnistumisen merkit:

- tulosteessa `Model:` ja `Range:`
- Ollama warmup
- subtask-id, esim. `PREFIX-001.1`
- verification-komento ajetaan
- workspacessa uusi commit, esim. `PREFIX-001.1: ...`
- agenttikansiossa `requirements\PROFILE\PREFIX-001.state.json`

Tarkista ajon jälkeen:

```powershell
cd WORKSPACE_ROOT
git log --oneline -5
git status

cd AGENT_ROOT
python -c "import json, pathlib; p=pathlib.Path(r'requirements/PROFILE/PREFIX-001.state.json'); print(p.read_text(encoding='utf-8') if p.exists() else 'NO STATE FILE')"
```

Jos käyttäjä pyysi jatkamaan ja ensimmäinen task on `DONE`, aja seuraava:

```powershell
python main.py --model MODEL --from PREFIX-002 --to PREFIX-002 --no-auto-push
```

Älä aja seuraavaa taskia, jos edellinen on `FAILED` tai `BLOCKED`. Lue state-tiedoston `lastFailureReason` ja `recommendedResumeStep`, korjaa task-JSON tai ympäristö, ja aja sama task uudelleen.

---

## 9. Jos ajo epäonnistuu

| Tuloste / oire | Korjaus |
|---|---|
| `Local agent profile not found` | `LOCAL_AGENT_PROFILE` väärin, tai `projects\PROFILE.json` puuttuu |
| HEAT-taskit | `LOCAL_AGENT_PROFILE` puuttuu tästä ikkunasta |
| Directory / path error | Profiilin polut eivät ole tämän koneen polkuja |
| `All selected ... tasks are DONE` | State-tiedostot ovat valmiista ajosta. Replayssa poista vain `*.state.json` |
| Testit menevät heti läpi valmiissa puussa | Living Graph -replayssa workspace ei ole commitissa `a93105d` |
| Ollama connection / model not found | Käynnistä Ollama, `ollama pull MODEL`, käytä listan tarkkaa nimeä |
| CUDA / memory | `--num-ctx 8192` |
| Commit failed | Git-nimi puuttuu, tai workspace ei ole git-repo |
| Auto-commit refused, dirty paths | Workspacessa oli jo muutoksia. Pysähdy ja kysy käyttäjältä |
| `GR-...` / spec readiness | Task-JSONista puuttuu verification, selector, scope tai sallittu polku |
| `dataExamples are not executable by the coordinator oracle` | Muuta `dataExamples` ajettaviksi objekteiksi ja lisää `targetArtifacts.function` |
| `No active or READY task found` | `dependsOn` ei ole `DONE`, tai `--from/--to` ei osu olemassa oleviin id:ihin |

Älä korjaa epäonnistumista kirjoittamalla tuotekoodia itse, ellei käyttäjä pyydä. Agentin kuuluu tehdä workspace-muutokset.

---

## 10. Raportoi käyttäjälle

Kerro lopuksi:

1. `MODE`, `PROFILE`, `MODEL`
2. Käytetyt polut
3. Onnistuiko profiilin lataus ja mitkä task-id:t löytyivät
4. Ajettiinko `python main.py`, millä `--from/--to`
5. Menikö task `DONE`, `FAILED` vai `BLOCKED`
6. Viimeisin workspace-commit
7. Jos epäonnistui: tarkka virhe ja mitä korjattiin

Älä väitä ajon onnistuneen, jos `main.py` ei palauttanut onnistumista tai state ei ole `DONE`.

---

## 11. Mitä ei saa tehdä

- Älä aja `python -m requirements_orchestrator`, ellei käyttäjä erikseen pyydä.
- Älä jätä `C:\Users\santt\...`-polkuja toisen koneen profiiliin.
- Älä aseta `autoPush` trueksi ensimmäisellä ajolla.
- Älä poista `PREFIX-001.json`-tiedostoja. Vain `*.state.json` saa poistaa replayssa.
- Älä aja Living Graph GRAPH-001:tä valmiissa workspace-puussa, jos tarkoitus on rakentaa alusta.
- Älä käytä `git reset --hard`, `git clean`, `git checkout` tai force-toimia ilman käyttäjän lupaa.
- Älä käynnistä rinnakkaisia agenttiajoja samaan workspaceen.
