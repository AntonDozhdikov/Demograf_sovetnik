"""Reproducible, self-contained Colab source builder. Uses no external file host."""
import base64, hashlib, io, json, zipfile
from pathlib import Path
NAME='TOTAL_DEMOGRAPHY_CFO_RESEARCH.ipynb'
CONFIG='''#@title 00 · Настройки эксперимента
MODE = "FULL_BUDGETED_12H" #@param ["FULL_BUDGETED_12H", "SMOKE", "FULL_RESEARCH_EXTENDED"]
WALLCLOCK_BUDGET_HOURS = 12 #@param {type:"number"}
SEED = 73 #@param {type:"integer"}
REPOSITORY = "AntonDozhdikov/Demograf_sovetnik" #@param {type:"string"}
REF = "main" #@param {type:"string"}
RUN_ID = "" #@param {type:"string"}
RESUME = True #@param {type:"boolean"}
LLM = "Qwen/Qwen3.5-4B" #@param ["Qwen/Qwen3.5-4B", "Qwen/Qwen3-4B-Instruct-2507", "Qwen/Qwen3.5-2B"]
AUTO_EXPERT = True #@param {type:"boolean"}
OPTIONAL_EXPERTS = False #@param {type:"boolean"}
MEMORY_TARGET = 0.68 #@param {type:"number"}
MEMORY_LIMIT = 0.84 #@param {type:"number"}
DOWNLOAD_ZIPS = False #@param {type:"boolean"}
# В конфигурации сохраняются только публичные параметры.
cfg = dict(mode=MODE, hours=float(WALLCLOCK_BUDGET_HOURS), seed=SEED, repo=REPOSITORY, ref=REF,
           run_id=RUN_ID.strip(), resume=RESUME, llm=LLM, gamma=0.982, memory_target=MEMORY_TARGET,
           memory_limit=MEMORY_LIMIT, llm_epochs=1, llm_accumulation=4, llm_microbatch=1, llm_max_length=1024,
           auto_expert=AUTO_EXPERT, experts=["Qwen/Qwen3.5-9B", "mistralai/Mistral-7B-Instruct-v0.3"] if OPTIONAL_EXPERTS else [])'''
BOOT='''#@title 00 · Распаковка проверенного исходного кода
import base64, hashlib, io, json, os, sys, tempfile, zipfile, runpy
from pathlib import Path
os.environ.update(HF_HUB_DISABLE_PROGRESS_BARS="1", HF_HUB_DISABLE_TELEMETRY="1",
                  TRANSFORMERS_VERBOSITY="error", TOKENIZERS_PARALLELISM="false", OMP_NUM_THREADS="1")
if sys.version_info < (3, 11):
    raise RuntimeError("Выберите среду Python 3.11 или новее")
def unpack(encoded, expected):
    bundle = base64.b64decode(encoded)
    if hashlib.sha256(bundle).hexdigest() != expected:
        raise ValueError("Повреждён исходный комплект. Откройте исходную копию ноутбука.")
    target = Path(tempfile.mkdtemp(prefix="td-src-", dir=Path.cwd()))
    with zipfile.ZipFile(io.BytesIO(bundle)) as z:
        for item in z.namelist():
            path = (target / item).resolve()
            if not path.is_relative_to(target):
                raise ValueError("Путь выходит за пределы пакета")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(z.read(item))
    builder = runpy.run_path(str(target / "build_notebook.py"))
    builder["build"](bundle, target / builder["NAME"])
    return target
SRC = unpack("""__PAYLOAD__""", "__SHA__")
print("Исходники проверены ·", SRC)'''
INSTALL='''#@title 00 · Совместимость пакетов и ресурсы
import subprocess, importlib, importlib.metadata
from packaging.requirements import Requirement
def setup():
    specs = [Requirement(r) for r in (SRC / "requirements.txt").read_text().splitlines() if r.strip()]
    def missing(r):
        if r.marker and not r.marker.evaluate():
            return False
        try:
            return not r.specifier.contains(importlib.metadata.version(r.name), prereleases=True)
        except importlib.metadata.PackageNotFoundError:
            return True
    install = [str(r) for r in specs if missing(r)]
    if install:
        print("Установка ·", ", ".join(install))
        cmd = [sys.executable, "-m", "pip", "install", "--quiet", "--disable-pip-version-check", *install]
        result = subprocess.run(cmd, text=True, capture_output=True)
        if result.returncode:
            raise RuntimeError("FAILED · Установка зависимостей. " + result.stderr[-1500:])
        importlib.invalidate_caches()
    for r in specs:
        if missing(r):
            raise RuntimeError(f"FAILED · Проверьте зависимость {r} и повторите запуск")
        mod = sys.modules.get(r.name.replace("-", "_"))
        active = getattr(mod, "__version__", None)
        if active and not r.specifier.contains(active, prereleases=True):
            raise RuntimeError(f"В памяти остался {r.name} {active}. Перезапустите среду и снова выполните все ячейки.")
    for name in list(sys.modules):
        if name == "total_demography" or name.startswith("total_demography."):
            del sys.modules[name]
    sys.path.insert(0, str(SRC))
setup()
from total_demography.pipeline import Run
run = Run(cfg, SRC, base=Path.cwd())'''
CONNECT='''#@title 01 · Доступ, проверка записи, восстановление
def connect():
    import getpass
    try:
        from google.colab import userdata
        secret = userdata.get("GITHUB_TOKEN")
    except (ImportError, KeyError, RuntimeError, TimeoutError):
        secret = None
    except Exception as exc:
        if type(exc).__name__ not in ("SecretNotFoundError", "NotebookAccessError"):
            raise
        secret = None
    if not secret:
        secret = getpass.getpass("GitHub · токен доступа (ввод скрыт) ")
    run.connect(secret.strip())
connect()'''
TITLES=[
('02','Данные Stage 1 и Stage 2','История, образовательные потоки, муниципалитеты, прогнозы TRIAD и старт 2026 года.'),
('03','Реестры и стоимость мер','Проверка 170 действий, 21 направления и региональных цен.'),
('04','Проверка до обучения','Балансы, полномочия, параллельный ход, сохранение, MAPPO и проба QLoRA на GPU.'),
('05','Калибровка','Синтетические профили, базовые политики и проверка устойчивости до 2300 года.'),
('06','Иерархический MAPPO','Бюджет эпизодов определяется по замеру. Ранняя остановка учитывает отложенные сценарии.'),
('07','Сравнение стратегий','Одинаковые контрольные сценарии и начальные условия.'),
('08','Корпус советчика','Восемь типов задач, поиск по реестрам и разделение по историческим стартам.'),
('09','Обучение QLoRA','Контроль до и после обучения, повторная загрузка адаптера, проверка JSON.'),
('10','Передача движка','Отдельный процесс проверяет ход, сохранение и числового советчика.'),
('11','Публикация результатов','После обратного чтения на экране появится ссылка на контракт.')]
def build(bundle,destination):
    cells=[]
    def add(source,code=False,form=False):
        meta={'cellView':'form'} if form else {}
        cell=dict(cell_type='code' if code else 'markdown',metadata=meta,source=source.splitlines(keepends=True),
                  id='td-cfo-%02d'%len(cells))
        if code:
            compile(source,'cell-'+cell['id'],'exec')
            cell.update(outputs=[],execution_count=None)
        cells.append(cell)
    add('''# TOTAL DEMOGRAPHY — CFO
**Исследовательский цикл 2.0** · 18 регионов ЦФО · 7 внешних округов · 170 мер

1. Выберите в Colab ускоритель **L4**. В резерве — T4. На CPU доступна проверка ядра.
2. Создайте секрет **GITHUB_TOKEN**, дайте ноутбуку доступ к нему. Нужны права **Contents — Read and write** только для указанного репозитория.
3. Выберите **Среда выполнения → Выполнить все**. После обрыва повторите запуск с теми же параметрами и `RESUME=True`.

По умолчанию включено обучение с бюджетом до 12 часов. Для короткой проверки выберите `SMOKE`. Оба режима записывают результаты в отдельные каталоги Stage 3 и проверяют их чтением. При открытом репозитории код, собственные веса и метрики будут общедоступны. Токен вводится только через секрет или скрытое поле. Google Drive не используется.

**Версия 2.0** · Для этой версии оставьте поле RUN_ID пустым при первом запуске. Контрольные точки 1.0 несовместимы с новой средой. Включённый AUTO_EXPERT разрешает дополнительную проверку советов компактной моделью при достаточной памяти. OPTIONAL_EXPERTS расширяет список кандидатов.

Начальное состояние 2026 года частично восстановлено. Состав домохозяйств, отраслевые связи, расходы и решения институтов включают сценарные допущения. Подробности и пропуски источников сохраняются в реестрах. Историческая проверка отделяет наблюдения от восстановленных рядов.''')
    add(CONFIG,True,True)
    content=base64.b64encode(bundle).decode()
    content='\n'.join(content[i:i+112] for i in range(0,len(content),112))
    add(BOOT.replace('__PAYLOAD__',content).replace('__SHA__',hashlib.sha256(bundle).hexdigest()),True,True)
    add(INSTALL,True,True)
    add('''### Ход эксперимента
Полоса показывает взвешенную долю этапов. Время до конца текущего этапа оценивается по выполненным шагам. Окончательный статус выводится в ячейке 11.''')
    add(CONNECT,True,True)
    for num,name,detail in TITLES:
        call=f'#@title {num} · {name}\n# {detail}\nrun.step({int(num)})'
        if num=='11':
            call=call.replace('run.step(11)','archives = run.step(11)')+'''
if DOWNLOAD_ZIPS and archives:
    from google.colab import files
    for item in archives:
        files.download(str(run.out / item["name"]))'''
        add(call,True)
    add('''### Как читать результат

**READY** означает успешное завершение обучения, повторную загрузку и проверенную публикацию. Для следующей стадии сохраните ссылку на `game_interface/game_handoff.json`. **PARTIAL_RESUMABLE** указывает на незавершённое обучение или технический режим. При **FAILED** устраните причину из сообщения и повторите запуск. В режиме SMOKE результат всегда технический.

В каталоге `stage_3_total_demography_CFO/runs/<run_id>/` доступны код и указатель на проверенные файлы. Модель использует оценки недостающих показателей. Цены мер и их эффекты сценарные. Дальние траектории служат для сравнения предпосылок.''')
    doc=dict(cells=cells,metadata=dict(kernelspec=dict(name='python3',language='python',display_name='Python 3'),
           language_info=dict(name='python'),accelerator='GPU',colab=dict(name=NAME,provenance=[],gpuType='L4')),
           nbformat=4,nbformat_minor=5)
    Path(destination).write_text(json.dumps(doc,ensure_ascii=False,indent=1)+'\n',encoding='utf-8')

def pack(root):
    from total_demography.pipeline import asset_files
    names=dict(asset_files(root))
    buf=io.BytesIO()
    with zipfile.ZipFile(buf,'w',compression=zipfile.ZIP_DEFLATED,compresslevel=9) as z:
        for k,f in sorted(names.items()):
            info=zipfile.ZipInfo(k,date_time=(2026,12,14,0,0,0))
            z.writestr(info,f.read_bytes(),compress_type=zipfile.ZIP_DEFLATED,compresslevel=9)
    return buf.getvalue()

if __name__=='__main__':
    from total_demography.factory import schema,handoff
    from total_demography.common import write
    root=Path(__file__).resolve().parent
    opts={}
    exec(CONFIG,opts)
    write(root/'game_interface/api.schema.json',schema())
    write(root/'game_interface/game_handoff.template.json',handoff(opts['cfg']))
    (root/'out').mkdir(exist_ok=True)
    build(pack(root),root/'out'/NAME)
    print((root/'out'/NAME).stat().st_size)
