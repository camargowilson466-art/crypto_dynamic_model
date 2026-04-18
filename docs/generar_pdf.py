"""
Generador de documentacion tecnica en PDF
Bot crypto_dynamic_model v5.x — 2026-04-04
"""

from fpdf import FPDF
from fpdf.enums import XPos, YPos
import os

FONT_DIR  = "C:/Windows/Fonts/"
OUTPUT    = os.path.join(os.path.dirname(os.path.abspath(__file__)), "documentacion_tecnica_bot.pdf")

# Colores
C_BG_DARK  = (18, 18, 28)
C_ACCENT   = (99, 179, 237)
C_GOLD     = (246, 173, 85)
C_WHITE    = (255, 255, 255)
C_H1       = (30, 64, 175)
C_H2       = (37, 99, 235)
C_H3       = (59, 130, 246)
C_CODE_BG  = (240, 244, 255)
C_CODE_FG  = (25, 25, 50)
C_TABLE_H  = (30, 64, 175)
C_TABLE_A  = (237, 242, 255)
C_TEXT     = (20, 20, 40)
C_MUTED    = (100, 116, 139)
C_BORDER   = (203, 213, 225)
C_GREEN    = (21, 128, 61)
C_RED      = (185, 28, 28)
C_ORANGE   = (180, 83, 9)


class PDF(FPDF):
    def __init__(self):
        super().__init__('P', 'mm', 'A4')
        self.set_auto_page_break(auto=True, margin=20)
        self.set_margins(18, 18, 18)
        # Registrar fuentes Unicode
        self.add_font('Sans',       fname=FONT_DIR + 'arial.ttf')
        self.add_font('Sans',  style='B', fname=FONT_DIR + 'arialbd.ttf')
        self.add_font('Sans',  style='I', fname=FONT_DIR + 'ariali.ttf')
        self.add_font('Mono',       fname=FONT_DIR + 'cour.ttf')
        self.add_font('Mono',  style='B', fname=FONT_DIR + 'courbd.ttf')
        self._cover_page = False

    # ── header / footer ──────────────────────────────────────────────────────
    def header(self):
        if self._cover_page or self.page_no() <= 1:
            return
        self.set_font('Sans', 'I', 7)
        self.set_text_color(*C_MUTED)
        self.cell(0, 5, 'DOCUMENTACION TECNICA — CRYPTO DYNAMIC MODEL BOT  v5.x')
        self.set_draw_color(*C_BORDER)
        self.line(18, self.get_y() + 5.5, 192, self.get_y() + 5.5)
        self.ln(7)

    def footer(self):
        if self._cover_page or self.page_no() <= 1:
            return
        self.set_y(-14)
        self.set_draw_color(*C_BORDER)
        self.line(18, self.get_y(), 192, self.get_y())
        self.set_font('Sans', 'I', 7)
        self.set_text_color(*C_MUTED)
        self.cell(0, 6, f'Pagina {self.page_no()}', align='C')

    # ── portada ──────────────────────────────────────────────────────────────
    def cover(self):
        self._cover_page = True
        self.add_page()
        self.set_fill_color(*C_BG_DARK)
        self.rect(0, 0, 210, 297, 'F')
        # banda lateral
        self.set_fill_color(*C_H1)
        self.rect(0, 0, 8, 297, 'F')
        # linea dorada
        self.set_fill_color(*C_GOLD)
        self.rect(8, 62, 185, 1.2, 'F')
        # titulo
        self.set_y(72)
        self.set_font('Sans', 'B', 26)
        self.set_text_color(*C_ACCENT)
        self.cell(0, 12, 'DOCUMENTACION TECNICA',
                  align='C', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_font('Sans', 'B', 19)
        self.set_text_color(*C_WHITE)
        self.cell(0, 10, 'CRYPTO DYNAMIC MODEL BOT',
                  align='C', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(4)
        self.set_fill_color(*C_GOLD)
        self.rect(55, self.get_y(), 100, 0.8, 'F')
        self.ln(6)
        self.set_font('Sans', '', 11)
        self.set_text_color(*C_GOLD)
        self.cell(0, 8, 'v5.x  |  Arquitectura · Scoring · ODE/EWS · Risk Engine',
                  align='C', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(3)
        self.set_font('Sans', '', 8.5)
        self.set_text_color(*C_MUTED)
        self.cell(0, 6, '2026-04-04   n_trades produccion: 2,139   n_trades backtest: 142,374',
                  align='C', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        # indice
        self.ln(16)
        secciones = [
            '01  Arquitectura General',
            '02  Flujo Completo de un Trade',
            '03  Modulo por Modulo',
            '04  Sistema de Scoring',
            '05  Modulos ODE y EWS',
            '06  Gestion de Riesgo',
            '07  calibration.json',
            '08  Problemas Conocidos y Deuda Tecnica',
            '09  Roadmap de Mejoras',
            '10  Guia de Operacion',
        ]
        for s in secciones:
            self.set_font('Sans', '', 10)
            self.set_text_color(160, 174, 210)
            self.set_x(55)
            self.cell(0, 6.5, s, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        # pie
        self.set_y(-30)
        self.set_fill_color(*C_GOLD)
        self.rect(8, self.get_y(), 185, 0.8, 'F')
        self.ln(4)
        self.set_font('Sans', 'I', 8)
        self.set_text_color(*C_MUTED)
        self.cell(0, 5, 'Generado automaticamente desde analisis estatico del codebase',
                  align='C', new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self._cover_page = False

    # ── helpers de seccion ───────────────────────────────────────────────────
    def section(self, num, title):
        self.add_page()
        self.set_fill_color(*C_H1)
        self.rect(18, self.get_y(), 3, 14, 'F')
        self.set_x(24)
        self.set_font('Sans', 'B', 9)
        self.set_text_color(*C_H2)
        self.cell(22, 7, f'SECCION {num}')
        self.set_font('Sans', 'B', 14)
        self.set_text_color(*C_H1)
        self.cell(0, 7, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_draw_color(*C_BORDER)
        self.line(18, self.get_y() + 2, 192, self.get_y() + 2)
        self.ln(6)

    def h2(self, title):
        self.ln(3)
        self.set_font('Sans', 'B', 11)
        self.set_text_color(*C_H2)
        self.cell(0, 7, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_fill_color(*C_H2)
        self.rect(18, self.get_y(), 174, 0.5, 'F')
        self.ln(3)

    def h3(self, title):
        self.ln(2)
        self.set_font('Sans', 'B', 9.5)
        self.set_text_color(*C_H3)
        self.cell(0, 6, title, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.ln(1)

    def body(self, text, indent=0):
        self.set_font('Sans', '', 9)
        self.set_text_color(*C_TEXT)
        self.set_x(18 + indent)
        self.multi_cell(174 - indent, 5, text)
        self.ln(1)

    def bullet(self, items, indent=4):
        self.set_font('Sans', '', 9)
        self.set_text_color(*C_TEXT)
        for item in items:
            self.set_x(18 + indent)
            self.cell(5, 5, chr(8226))
            self.set_x(18 + indent + 5)
            self.multi_cell(169 - indent, 5, str(item))

    def kv(self, key, val, indent=4):
        self.set_x(18 + indent)
        self.set_font('Sans', 'B', 9)
        self.set_text_color(*C_H1)
        self.cell(30, 5, key + ':')
        self.set_font('Sans', '', 9)
        self.set_text_color(*C_TEXT)
        self.multi_cell(140, 5, str(val))

    def code(self, lines, small=False):
        fs = 7 if small else 7.5
        lh = 4.2 if small else 4.7
        total = len(lines) * lh + 5
        if self.get_y() + total > 272:
            self.add_page()
        self.set_fill_color(*C_CODE_BG)
        self.set_draw_color(*C_BORDER)
        y0 = self.get_y()
        self.rect(18, y0, 174, total, 'FD')
        self.set_y(y0 + 2.5)
        self.set_font('Mono', '', fs)
        for line in lines:
            s = line.strip()
            if s.startswith('#') or s.startswith('//'):
                self.set_text_color(*C_GREEN)
            elif '=>' in s or s.startswith('>>>'):
                self.set_text_color(*C_H2)
            else:
                self.set_text_color(*C_CODE_FG)
            self.set_x(21)
            self.cell(168, lh, line, new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        self.set_y(y0 + total + 2)
        self.set_text_color(*C_TEXT)

    def table(self, headers, rows, col_widths=None, small=False):
        fs = 7.5 if small else 8.5
        rh = 5.5 if small else 6
        n = len(headers)
        total_w = 174
        if col_widths is None:
            col_widths = [total_w / n] * n
        # header
        self.set_fill_color(*C_TABLE_H)
        self.set_text_color(*C_WHITE)
        self.set_font('Sans', 'B', fs)
        self.set_draw_color(*C_BORDER)
        for i, h in enumerate(headers):
            self.set_x(18 + sum(col_widths[:i]))
            self.cell(col_widths[i], rh, str(h), border=1, fill=True, align='C')
        self.ln()
        # rows
        for ri, row in enumerate(rows):
            fill = ri % 2 == 1
            bg = C_TABLE_A if fill else C_WHITE
            self.set_fill_color(*bg)
            self.set_text_color(*C_TEXT)
            self.set_font('Sans', '', fs)
            # calcular altura max
            max_h = rh
            for ci, cell in enumerate(row):
                txt = str(cell)
                # num chars por linea estimado
                chars_per_line = int(col_widths[ci] / (fs * 0.42))
                if chars_per_line > 0:
                    lines_needed = max(1, (len(txt) // chars_per_line) + 1)
                    max_h = max(max_h, rh * lines_needed)
            if self.get_y() + max_h > 272:
                self.add_page()
                self.set_fill_color(*C_TABLE_H)
                self.set_text_color(*C_WHITE)
                self.set_font('Sans', 'B', fs)
                for i, h in enumerate(headers):
                    self.set_x(18 + sum(col_widths[:i]))
                    self.cell(col_widths[i], rh, str(h), border=1, fill=True, align='C')
                self.ln()
                self.set_fill_color(*bg)
                self.set_text_color(*C_TEXT)
                self.set_font('Sans', '', fs)
            y0 = self.get_y()
            for ci, cell in enumerate(row):
                self.set_xy(18 + sum(col_widths[:ci]), y0)
                self.multi_cell(col_widths[ci], rh, str(cell), border=1, fill=fill)
            self.set_y(y0 + max_h)
        self.ln(2)

    def hr(self):
        self.ln(2)
        self.set_draw_color(*C_BORDER)
        self.line(18, self.get_y(), 192, self.get_y())
        self.ln(3)

    def spacer(self, h=3):
        self.ln(h)


# ══════════════════════════════════════════════════════════════════════════════
# CONTENIDO
# ══════════════════════════════════════════════════════════════════════════════

def build(p: PDF):

    # ── PORTADA ───────────────────────────────────────────────────────────────
    p.cover()

    # ══════════════════════════════════════════════════════════════════════════
    # SECCION 1
    # ══════════════════════════════════════════════════════════════════════════
    p.section('1', 'ARQUITECTURA GENERAL')

    p.h2('1.1  Diagrama de Modulos y Conexiones')
    p.code([
        '┌──────────────────────────────────────────────────────────┐',
        '│                      ENTRY POINT                         │',
        '│                       main.py                            │',
        '│  RiskEngine · PaperTrader · PoolCapitalTracker           │',
        '│  BasketManager · HarvestCycleManager                     │',
        '└─────────────────────┬────────────────────────────────────┘',
        '                      │ orquesta',
        '        ┌─────────────▼──────────────────┐',
        '        │     scanner/live_mode.py         │',
        '        │  9 threads daemon concurrentes   │',
        '        └──────┬────────────┬─────────────┘',
        '          T2(60s)       T3(300s)    T6(30s)',
        '             └───────────┬───────────┘',
        '                         │ analyze_symbol()',
        '        ┌────────────────▼──────────────────┐',
        '        │   scanner/momentum_scanner.py       │',
        '        │   _compute_metrics()  → raw vars    │',
        '        │   _compute_ode_metrics() → G*       │',
        '        │   _compute_ews_metrics() → Phi      │',
        '        │   compute_scanner_score() → 0-100   │',
        '        │   _apply_demerits() → penalizaciones│',
        '        │   _classify_signal() → tipo señal   │',
        '        └────────────────┬──────────────────┘',
        '                         │ señal + score + G* + Phi',
        '        ┌────────────────▼──────────────────┐',
        '        │    trading/risk_engine.py           │',
        '        │    evaluate_entry() — 16+ gates     │',
        '        └──────────┬────────────────────────┘',
        '          REJECT ◄─┤►─ APPROVE (TradeParams)',
        '        ┌──────────▼────────────────────────┐',
        '        │    trading/paper_trader.py          │',
        '        │    process_signal() → abrir trade   │',
        '        │    update_all() cada 5s             │',
        '        │    _check_trade() → 11 condiciones  │',
        '        └──────────┬────────────────────────┘',
        '                   │ evento de cierre',
        '        ┌──────────▼────────────────────────┐',
        '        │    trading/trade_logger.py          │',
        '        │    paper_trades.csv (43 columnas)   │',
        '        │    trades_log.jsonl                 │',
        '        └────────────────────────────────────┘',
        '                   │',
        '        ┌──────────▼────────────────────────┐',
        '        │  calibration.json  (TTL cache 60s) │',
        '        │  pesos · kelly · Markov · ODE · EWS│',
        '        └────────────────────────────────────┘',
    ], small=True)

    p.h2('1.2  Tabla de Modulos')
    p.table(
        ['Archivo', 'Responsabilidad', 'Frecuencia'],
        [
            ['main.py', 'Orquestador principal — inicializa todos los modulos', 'Una vez al inicio'],
            ['scanner/live_mode.py', 'Motor de 9 threads daemon del scanner live', '9 threads continuos'],
            ['scanner/momentum_scanner.py', 'Calculo de metricas y score por simbolo (3252 lineas)', 'Cada 60s (T2) / 300s (T3)'],
            ['trading/risk_engine.py', 'Filtros de entrada 16 gates + sizing (1539 lineas)', 'Por señal recibida'],
            ['trading/paper_trader.py', 'Ciclo de vida de posiciones Pool B + BasketManager Pool A (2261 lineas)', 'update_all() cada 5s'],
            ['trading/trade_logger.py', 'Persistencia CSV 43 columnas + JSONL thread-safe (321 lineas)', 'Por evento de trade'],
            ['trading/stats_engine.py', 'Metricas WR, PF, drawdown, health score', 'Cada 5 minutos'],
            ['model/dynamic_model.py', 'Modelo Ridge ODE — solo Mode 1, analisis individual', 'Bajo demanda'],
            ['scanner/historical_mode.py', 'Simulacion historica tick-by-tick (backtest)', 'Por backtest'],
            ['synthetic_test.py', 'Suite 15 tests + grid search de calibracion', 'Manual'],
            ['calibration.json', 'Pesos, umbrales, Markov, ODE/EWS config — cache TTL=60s', 'Leido continuamente'],
        ],
        col_widths=[52, 82, 40], small=True
    )

    p.h2('1.3  Los 9 Threads de live_mode.py')
    p.table(
        ['Thread', 'Nombre', 'Intervalo', 'Funcion'],
        [
            ['T1', 'live-price', '5s', 'price_updater_thread() — ticker + orderbook top 20'],
            ['T2', 'live-top20', '60s', 'top20_rescan_thread() — re-scan completo top 20'],
            ['T3', 'live-full', '300s', 'full_rescan_thread() — re-ranking total ~146 pares USDT'],
            ['T4', 'live-ticker', '60s', 'ticker_watcher_thread() — pumps fuera del ranking'],
            ['T5', 'live-keyboard', '50ms', 'keyboard_listener_thread() — navegacion UI 10 vistas'],
            ['T6', 'jenkins-scanner', '30s', 'jenkins_scanner_thread() — fuerza parabolica, doble anti-freeze'],
            ['T7', 'sector-detector', '10min', 'sector_detector_thread() — activaciones sectoriales'],
            ['T8', 'binance-recalibrator', '6h', 'Recalibracion Markov/Kelly desde Binance'],
            ['T9', 'hmm-regime', '1h', 'HMM shadow mode — estados BULL/LATERAL/BEAR'],
        ],
        col_widths=[10, 38, 16, 110], small=True
    )

    # ══════════════════════════════════════════════════════════════════════════
    # SECCION 2
    # ══════════════════════════════════════════════════════════════════════════
    p.section('2', 'FLUJO COMPLETO DE UN TRADE')

    p.h2('2.1  Ciclo de vida paso a paso')
    p.code([
        'PASO  1: MarketStore almacena OHLCV 5m/1h de Binance en disco',
        'PASO  2: live_mode T2/T3 lanza analyze_symbol() por simbolo (ThreadPoolExecutor)',
        'PASO  3: momentum_scanner._compute_metrics()     → dZdt, ATR, vol, momentum, MA',
        'PASO  4: momentum_scanner._compute_ode_metrics() → sigma0, C0, m0, R0, G*, dG/dt',
        'PASO  5: momentum_scanner._compute_ews_metrics() → AR1, VarRatio, Skewness, Phi',
        'PASO  6: momentum_scanner.compute_scanner_score()→ suma ponderada 5 componentes = 0-100',
        'PASO  7: momentum_scanner._apply_demerits()      → penalizaciones aditivas (-4 a -8 pts)',
        'PASO  8: momentum_scanner._classify_signal()     → HPP / MOMENTUM_BUILD / ACCUMULATION',
        'PASO  9: live_mode.process_signal()              → recibe señal con metadata completa',
        'PASO 10: risk_engine.evaluate_entry()            → 16+ gates secuenciales',
        'PASO 11: Gates pasados → _calculate_levels() + _calculate_position_size()',
        'PASO 12: paper_trader.process_signal()           → crea Trade dataclass 40+ campos',
        'PASO 13: trade_logger.log_open()                 → fila en CSV + JSONL',
        'PASO 14: paper_trader.update_all() cada 5s       → llama _check_trade()',
        'PASO 15: _check_trade()                          → evalua 11 condiciones de salida',
        'PASO 16: Condicion cumplida → _close(reason, exit_price, qty)',
        'PASO 17: trade_logger.log_close()                → PnL final en CSV + JSONL',
        'PASO 18: stats_engine                            → actualiza WR, PF, circuit breakers, Markov',
    ])

    p.h2('2.2  Detalle por paso')
    p.table(
        ['Paso', 'Funcion', 'Que decide', 'Si falla'],
        [
            ['1', 'market_store.update_all()', 'Descarga y almacena OHLCV', 'Sin datos → simbolo se salta'],
            ['2', 'top20_rescan_thread()', 'Itera top 20 en pool de threads', 'Thread muerto → reinicio automatico'],
            ['3', '_compute_metrics()', 'dZdt, ATR, vol, momentum, MA', 'Exception → simbolo excluido del ranking'],
            ['4', '_compute_ode_metrics()', 'G*, dG/dt a partir de sigma0/C0/m0/R0', 'Exception → G*=0, Gate 12b rechaza'],
            ['5', '_compute_ews_metrics()', 'AR1, VarRatio, Skewness, Phi', 'Exception → Phi=0, solo log-only → no bloquea'],
            ['6', 'compute_scanner_score()', 'Score ponderado 0-100', 'NaN en componente → score=0, simbolo descartado'],
            ['7', '_apply_demerits()', 'Penalizaciones aditivas por condicion', 'Sin buy_ratio → demerit omitido silenciosamente'],
            ['8', '_classify_signal()', 'HPP / MOM_BUILD / ACCUM / NORMAL', 'score < 25 → NORMAL, no se procesa mas'],
            ['9', 'process_signal()', 'Enruta señal al risk engine', 'score < minimo → descarta sin log'],
            ['10', 'evaluate_entry()', '16+ gates secuenciales', 'Cualquier gate → REJECT con motivo registrado'],
            ['11', '_calculate_levels()', 'SL, TP1/2/3, qty, leverage', 'RR < 1.5 → Gate 13 rechaza'],
            ['12', 'paper_trader.process_signal()', 'Crea trade, añade a posiciones', 'Lock timeout → señal descartada'],
            ['13', 'log_open()', 'Escribe CSV + JSONL thread-safe', 'Error I/O → log omitido, trade continua en memoria'],
            ['14', 'update_all()', 'Loop principal cada 5s', 'Exception → continua en proximo ciclo'],
            ['15', '_check_trade()', 'Evalua 11 condiciones de salida', 'Sin precio live → skip hasta proximo ciclo'],
            ['16', '_close(reason)', 'Cierre parcial (40%/35%) o total', 'Exception → trade queda abierto hasta siguiente ciclo'],
            ['17', 'log_close()', 'Registra PnL final', 'Error I/O → PnL calculado en memoria pero no persistido'],
            ['18', 'stats_engine', 'WR, Markov, circuit breakers', 'Error → estado anterior se preserva'],
        ],
        col_widths=[9, 42, 65, 58], small=True
    )

    # ══════════════════════════════════════════════════════════════════════════
    # SECCION 3
    # ══════════════════════════════════════════════════════════════════════════
    p.section('3', 'MODULO POR MODULO')

    p.h2('scanner/momentum_scanner.py  (3,252 lineas)')
    p.body('Proposito: Analisis tecnico multi-componente de todos los pares USDT y generacion de señales clasificadas.')
    p.body('Estructura: No hay clase — funciones de nivel modulo.')
    p.h3('Metodos clave')
    p.table(
        ['Metodo', 'Que hace', 'Cuando se llama'],
        [
            ['analyze_symbol()', 'Pipeline completo para un simbolo', 'ThreadPoolExecutor desde el scanner'],
            ['_compute_metrics(df)', 'Calcula dZdt, ATR, vol, momentum, MA5/18/99', 'Dentro de analyze_symbol()'],
            ['_compute_ode_metrics(metrics)', 'Calcula G* y dG/dt desde sigma0, C0, m0, R0', 'Dentro de analyze_symbol()'],
            ['_compute_ews_metrics(df)', 'Calcula Phi(t) de bifurcacion', 'Dentro de analyze_symbol()'],
            ['compute_scanner_score(metrics, pesos)', 'Suma ponderada de 5 componentes → score 0-100', 'Despues de _compute_metrics()'],
            ['_apply_demerits(score, metrics)', 'Aplica tabla de penalizaciones aditivas', 'Despues de compute_scanner_score()'],
            ['_classify_signal(score, phase)', 'Asigna HPP / MOM_BUILD / ACCUM / NORMAL', 'Despues de _apply_demerits()'],
            ['_get_calib_full()', 'Lee calibration.json con cache TTL=60s', 'Cualquier funcion que necesite parametros'],
            ['save_scan_to_history(results)', 'Append al CSV scan_history.csv', 'Al final de cada scan completo'],
            ['load_streaks_from_history()', 'Calcula rachas O(N) por simbolo desde CSV', 'Al inicio de cada scan'],
        ],
        col_widths=[52, 74, 48], small=True
    )
    p.h3('Variables de estado globales')
    p.code([
        '_ultimo_precio_por_token: dict   # PTC cache de precios',
        '_ultimo_signal_por_token: dict   # cache señales actuales',
        '_ultimo_score_por_token:  dict   # cache scores actuales',
        '_ultimo_atr_por_token:    dict   # cache ATR (fallback SL: 2% del precio)',
        '_calib_cache:             dict   # calibration.json deserializado',
        '_calib_cache_ts:          float  # timestamp de ultima lectura (TTL=60s)',
    ])
    p.h3('Posibles problemas')
    p.bullet([
        'En historical_mode, _compute_ode_metrics() se llama ~50 veces/tick. TTL=60s mitiga I/O pero no el overhead de deserializacion fuera del TTL.',
        'load_streaks_from_history() procesa todo el CSV en cada scan (O(N)). Con 90 dias de sesiones puede alcanzar 130K+ lineas.',
    ])

    p.hr()
    p.h2('trading/risk_engine.py  (1,539 lineas)')
    p.body('Proposito: Validar señales mediante 16+ gates y calcular parametros de entry (sizing, SL, TP, leverage).')
    p.body('Clase principal: RiskEngine')
    p.h3('Metodos clave')
    p.table(
        ['Metodo', 'Que hace', 'Cuando se llama'],
        [
            ['evaluate_entry(signal_dict)', 'Ejecuta todos los gates. Retorna (approved, reason, params)', 'Por cada señal del scanner'],
            ['_determine_direction()', 'Decide LONG/SHORT por tipo señal y mom_dir', 'Gate 6'],
            ['_detect_vol_regime(atr_pct)', 'Clasifica EXTREME/HIGH/NORMAL/LOW', '_get_sl_mult()'],
            ['_get_sl_mult(regime)', 'Retorna multiplicador de SL segun regimen', '_calculate_levels()'],
            ['_calculate_levels()', 'Calcula SL, TP1, TP2, TP3 en precio absoluto', 'Gate 15'],
            ['_calculate_position_size()', 'Kelly fraction + ajustes → qty final', 'Gate 15'],
            ['_check_p_tp1_minima()', 'Verifica probabilidad minima de alcanzar TP1', 'Gate 13.5'],
            ['_calcular_max_trades_dinamico()', 'Max trades segun capital y WR actual', 'Gate 4'],
            ['check_pool_a_entry()', 'Valida si la señal califica para Pool A (basket)', 'evaluate_entry()'],
        ],
        col_widths=[52, 74, 48], small=True
    )
    p.h3('Variables de estado importantes')
    p.code([
        'capital:             float    # capital total de la sesion',
        'consecutive_losses:  int      # gate 1 — circuit breaker',
        'daily_pnl:           float    # gate 2 — daily loss',
        'drawdown_peak:       float    # gate 3 — drawdown maximo',
        'trades_abiertos:     list     # gate 4 — max trades',
        'pausa_hasta:         datetime # timestamp de fin de pausa activa',
    ])
    p.h3('Posibles problemas')
    p.bullet([
        'Gate 7b (BEAR filter) deshabilitado — codigo en lineas 508-511 comentadas.',
        'Gate 12c (EWS Phi) en log_only — no bloquea entradas aunque Phi < umbral.',
        'P(TP1) en calibration.json muestra sesgo negativo severo (hasta -0.346). Gate 13.5 es menos estricto de lo optimo.',
    ])

    p.hr()
    p.h2('trading/paper_trader.py  (2,261 lineas)')
    p.body('Proposito: Gestionar ciclo de vida de posiciones Pool B y coordinar BasketManager Pool A.')
    p.body('Clases principales: PaperTrader + BasketManager')
    p.h3('Metodos clave — PaperTrader')
    p.table(
        ['Metodo', 'Que hace', 'Cuando se llama'],
        [
            ['process_signal()', 'Abre trade, crea Trade dataclass 40+ campos, llama log_open', 'Por señal aprobada'],
            ['update_all()', 'Ciclo de gestion de todas las posiciones (5s)', 'Cada 5 segundos'],
            ['_check_trade(trade, price)', 'Evalua 11 condiciones de salida por prioridad', 'Dentro de update_all()'],
            ['_close(reason, price, qty)', 'Cierra trade parcial o total, calcula PnL', 'Cuando condicion se cumple'],
            ['_calc_pnl(trade, exit, qty)', 'gross=(exit-entry)*qty; fee=0.001*entry*qty; pnl=gross-fee', 'Dentro de _close()'],
            ['close_all_at_market()', 'Pre-fetch precios fuera del lock → cierre masivo en shutdown', 'En shutdown del sistema'],
            ['get_performance()', 'Retorna dict con WR, PF, PnL, drawdown, consecutivas', 'StatsEngine y dashboard'],
        ],
        col_widths=[46, 87, 41], small=True
    )
    p.h3('Metodos clave — BasketManager')
    p.table(
        ['Metodo', 'Que hace', 'Cuando se llama'],
        [
            ['on_startup()', 'Recovery de estado persistido + cierre de basket activo al reiniciar', 'Al arrancar main.py'],
            ['add_signal()', 'Valida señal + filtros sector/sesgo/leverage. Acumula pendientes', 'Por señal Pool A'],
            ['_try_open_basket()', 'Si >= 2 señales validas → abre basket Pool A', 'Desde add_signal()'],
            ['_monitor_basket()', 'Evalua target/trailing/timeout/SL del basket cada 15s', 'Thread daemon'],
            ['_cerrar_basket(reason)', 'Cierre de todas las posiciones del basket con log', 'Condicion de salida basket'],
            ['_calc_pnl_neto()', 'PnL neto = bruto - fees_ap - slip_ap - fees_ci - slip_ci', 'En _monitor_basket()'],
        ],
        col_widths=[46, 87, 41], small=True
    )
    p.h3('Variables de estado importantes')
    p.code([
        'positions:        list[Trade]    # posiciones Pool B activas',
        'basket_state:     BasketState    # LIBRE/ACTIVO/CERRANDO/COOLDOWN',
        'basket_positions: list[Posicion] # posiciones Pool A activas',
        'peak_pnl:         float          # maximo PnL basket (para trailing)',
        'floor_pnl:        float          # max(peak*0.65, fees*1.1)',
        'pending_signals:  list           # señales esperando llenado parcial (MAX_PENDING=2)',
        'token_cooldowns:  dict           # {symbol: datetime} post-SL individual',
    ])

    p.hr()
    p.h2('trading/trade_logger.py  (321 lineas)')
    p.body('Proposito: Persistir eventos de trades en CSV (43 columnas) y JSONL thread-safe.')
    p.body('Clase principal: TradeLogger')
    p.table(
        ['Metodo', 'Que hace'],
        [
            ['log_open(trade)', 'Escribe fila de apertura en CSV con todos los campos del trade'],
            ['log_close(trade, reason, exit_price, pnl)', 'Escribe cierre con PnL, motivo y duracion'],
            ['log_partial(trade, reason, pct, price, pnl)', 'Cierre parcial TP1 (40%) / TP2 (35%)'],
            ['log_trade_event(event_dict)', 'Append a trades_log.jsonl — un JSON por linea'],
            ['_migrate_header_if_needed()', 'Migra CSV antiguo añadiendo columnas ODE/EWS (añadidas 2026-04-03)'],
        ],
        col_widths=[74, 100], small=True
    )
    p.code([
        '_write_lock:   threading.Lock  # evita race conditions en escritura CSV',
        '_migrate_lock: threading.Lock  # garantiza solo una migracion simultanea',
    ])

    p.hr()
    p.h2('scanner/historical_mode.py  (629 lineas)')
    p.body('Proposito: Simulacion historica tick-by-tick usando klines almacenadas (backtest).')
    p.body('Clase principal: HistoricalSimulator')
    p.table(
        ['Constante', 'Valor', 'Descripcion'],
        [
            ['SCAN_EVERY_TICKS', '4', 'Ejecuta scanner cada 4 ticks del timeline'],
            ['SCORE_MIN_OPEN', '25.0', 'Score minimo para que una señal genere trade'],
        ],
        col_widths=[50, 20, 104], small=True
    )
    p.bullet([
        'Circuit breakers deshabilitados durante simulacion para no contaminar el backtest.',
        'No replica condiciones reales de liquidez ni slippage de mercado.',
        '_get_btc_phase_at(date): cache diario de market phase historica BTC vs MA200.',
    ])

    p.hr()
    p.h2('model/dynamic_model.py  (245 lineas)')
    p.body('Proposito: Modelo Ridge regression para estimar dP/dt. Solo usado en Mode 1 (analisis individual).')
    p.body('Clase principal: DynamicModel')
    p.code([
        '# Ecuacion ODE aproximada:',
        'dP/dt = (k1 * dA/dt + k2 * ATR + k3 * Volume + k4 * Momentum) / eta',
        '',
        '# Construccion de la matriz de features:',
        'build_feature_matrix(df):  X = [dA/dt, ATR(t-1), ATR(t-2), Volume, Momentum]',
        '',
        '# Ajuste del modelo:',
        'fit_model(X, y):  StandardScaler → Ridge(alpha=1.0) → fit',
        '',
        '# NOTA: Este modulo NO se usa en el pipeline del scanner.',
        '# Solo en Mode 1 de main.py para analisis exploratorio.',
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # SECCION 4
    # ══════════════════════════════════════════════════════════════════════════
    p.section('4', 'SISTEMA DE SCORING')

    p.h2('4.1  Formula del Score')
    p.code([
        'SCORE = pesos["E"] * E  +  pesos["M"] * M  +  pesos["A"] * A',
        '      + pesos["V"] * V  +  pesos["MA"] * MA',
        '',
        '# Pesos en produccion (calibration.json, 2026-04-04):',
        'MA (Alineacion medias moviles) = 0.3051   # mayor peso',
        'A  (Compresion ATR)            = 0.1997',
        'E  (Energia dZdt)              = 0.1713',
        'V  (Volumen relativo)          = 0.1740',
        'M  (Momentum)                  = 0.1498   # menor peso',
        '# SUMA = 1.0000  (normalizado por apply_optimal_params())',
    ])

    p.h2('4.2  Componentes Individuales')

    p.h3('Componente E — Energia dZdt  [señal REACTIVA]')
    p.code([
        'sigmas = (dZdt_last - dZdt_mean) / dZdt_std',
        'energy_score = min(max(sigmas / 3.0 * 100, 0), 100)',
        '',
        '# Si dZdt_std <= 1e-12 (mercado completamente plano):',
        'energy_score = 50.0 if dZdt_last > dZdt_mean else 0.0',
        '',
        '# Mide si la energia actual supera la media en unidades sigma.',
        '# Reactivo: confirma que algo esta ocurriendo, no lo predice.',
    ])

    p.h3('Componente M — Momentum  [señal REACTIVA]')
    p.code([
        'mom_pct = mom * 100.0',
        'if mom_pct >= 0:',
        '    momentum_score = min(50.0 + mom_pct * 12.5, 100.0)',
        'else:',
        '    momentum_score = max(50.0 + mom_pct * 5.0, 0.0)',
        '# Pendiente asimetrica: positiva sube rapido, negativa baja lento',
    ])

    p.h3('Componente A — Compresion ATR  [señal PREDICTIVA — mayor peso]')
    p.code([
        '# Intensidad (60% del componente A):',
        'compression = max((atr_mean - atr_last) / atr_mean, 0.0)',
        'atr_intens_score = min(compression * 200.0, 100.0)',
        '',
        '# Duracion (40% del componente A):',
        '# Umbral de compresion: atr_mean * 0.70',
        '# Nro de velas consecutivas con ATR < umbral:',
        'dur < 4:   →  0    dur < 8:   → 25',
        'dur < 16:  → 60    dur < 30:  → 85    dur >= 30: → 100',
        '',
        'atr_comp_score = atr_intens_score * 0.60 + dur_score * 0.40',
    ])

    p.h3('Componente V — Volumen Relativo  [señal REACTIVA]')
    p.code([
        'ratio = vol_last / vol_mean',
        'volume_score = min(max((ratio - 1.0) * 100.0, 0.0), 100.0)',
    ])

    p.h3('Componente MA — Alineacion de Medias Moviles  [señal REACTIVA]')
    p.code([
        '# MA5, MA18, MA99 calculadas sobre closes de velas 5m',
        'cur > MA5 > MA18 > MA99  →  100   # alineacion perfecta alcista',
        'cur > MA18 > MA99        →   60   # tendencia media',
        'cur > MA99               →   30   # solo sobre MA larga',
        'else                     →    0   # sin tendencia estructural',
    ])

    p.h2('4.3  Sistema de Demeritos (Aditivo)')
    p.table(
        ['Condicion', 'Efecto en Score'],
        [
            ['var_1h < -1.5%', '-8 puntos'],
            ['var_24h > 5%', '-6 puntos'],
            ['no_accum (sin acumulacion previa detectada)', '-5 puntos'],
            ['buy_sell_ratio < 0.45', '-4 puntos'],
            ['wall detectado en orderbook', '-5 puntos'],
            ['high_mom_no_atr (momentum alto sin compresion ATR)', '-4 puntos'],
            ['buy_sell_ratio > 0.55', '+3 puntos (bonus positivo)'],
        ],
        col_widths=[120, 54], small=True
    )

    p.h2('4.4  Umbrales de Clasificacion (Dinamicos por Market Phase)')
    p.table(
        ['Señal', 'Umbral BULL', 'Umbral BEAR'],
        [
            ['HIGH_PROB_PUMP', '>= 60', '>= 48'],
            ['MOMENTUM_BUILD', '>= 45', '>= 38'],
            ['ACCUMULATION', '>= 25', '>= 25'],
            ['NORMAL (no procesado)', '< 25', '< 25'],
        ],
        col_widths=[80, 47, 47], small=True
    )
    p.body('Market phase se determina por BTC vs MA200 en velas diarias. Si BTC > MA200 → BULL, else BEAR.')

    # ══════════════════════════════════════════════════════════════════════════
    # SECCION 5
    # ══════════════════════════════════════════════════════════════════════════
    p.section('5', 'MODULOS ODE Y EWS')

    p.h2('5.1  ODE — _compute_ode_metrics()')
    p.h3('Variables calculadas')
    p.table(
        ['Variable', 'Descripcion', 'Calculo exacto'],
        [
            ['sigma_0', 'Volatilidad local', 'std() de retornos de las ultimas N velas'],
            ['C_0', 'Compresion ATR', '(atr_mean - atr_last) / atr_mean'],
            ['m_0', 'Momentum', 'Retorno de las ultimas N velas'],
            ['R_0', 'Ratio de volumen', 'vol_last / vol_mean'],
            ['G_star', 'Energia disponible para movimiento', 'Ver formula abajo'],
            ['dG/dt', 'Tasa de cambio de G*', 'G_star actual menos G_star de la vela anterior (cache local)'],
        ],
        col_widths=[28, 50, 96], small=True
    )
    p.h3('Formula de G*')
    p.code([
        'G_star_LONG = 1.20 * sigma_0 * max(C_0, 0) * max(m_0, 0) * R_0 / 0.30',
        '',
        '# Factor 1.20 / 0.30 = 4.0 → multiplicador de escala empirico',
        '# max(C_0, 0) → G* solo positivo cuando hay compresion real de ATR',
        '# max(m_0, 0) → G* solo positivo cuando momentum es positivo',
        '# G_star = 0 en mercado plano (C_0=0) o bajista (m_0<0)',
    ])
    p.h3('Umbrales y sizing de G* (calibration.json: ode_config)')
    p.table(
        ['Parametro', 'Valor', 'Efecto'],
        [
            ['G_star_min', '0.005', 'Por debajo → REJECT en Gate 12b'],
            ['G_star_weak', '0.010', 'G* bajo → sizing reducido al 30%'],
            ['G_star_strong', '0.020', 'G* fuerte → sizing pleno al 100%'],
        ],
        col_widths=[50, 30, 94], small=True
    )
    p.code([
        'if G_star >= G_star_strong:  ode_sizing = 1.0   # sizing completo',
        'elif G_star >= G_star_weak:  ode_sizing = 0.6   # sizing medio',
        'elif G_star >= G_star_min:   ode_sizing = 0.3   # sizing reducido',
        'else:                        REJECT             # Gate 12b bloquea',
    ])
    p.body('Estado actual: ACTIVO (ode_config.enabled = true). Es el gate mas efectivo para filtrar señales en mercado plano donde G*=0.')

    p.h2('5.2  EWS — _compute_ews_metrics()')
    p.h3('Early Warning Signals calculados')
    p.table(
        ['Variable', 'Descripcion', 'Señal de'],
        [
            ['AR1', 'Autocorrelacion lag-1 de retornos', 'Critical Slowing Down — sistema cerca de bifurcacion'],
            ['VarRatio', 'Incremento de varianza rolling', 'Inestabilidad creciente del sistema'],
            ['Skewness', 'Asimetria de la distribucion de retornos', 'Sesgo de la presion compradora/vendedora'],
            ['C0_norm', 'Compresion ATR normalizada', 'Peso 0.20 en el z-score compuesto'],
            ['sigma_norm', 'Volatilidad normalizada', 'Peso 0.15 en el z-score compuesto'],
        ],
        col_widths=[28, 60, 86], small=True
    )
    p.h3('Formula de Phi(t)')
    p.code([
        '# z = suma ponderada de 7 indicadores normalizados [0, 1]',
        'z = w_AR1*AR1_norm + w_Var*Var_norm + w_Skew*Skew_norm',
        '  + 0.20*C0_norm + 0.15*sigma_norm + ...',
        '',
        '# Sigmoide con ganancia ganancia_sigmoide = 4.0:',
        'Phi = 1 / (1 + exp(-4 * (z - 0.5)))',
        '',
        '# Umbrales (calibration.json: ews_config):',
        'phi_prepump = 0.65   # bifurcacion inminente → sizing_prepump=1.0',
        'phi_watch   = 0.55   # vigilancia           → sizing_watch=0.5',
    ])
    p.h3('Por que Phi_max = 0.487 en datos historicos (problema conocido)')
    p.body('El punto de corte de la sigmoide esta en z=0.5. En datos historicos de backtest, la suma ponderada z raramente alcanza 0.5 simultaneamente. Causa probable: los pesos internos de los 7 indicadores fueron calibrados con datos de sesiones especificas que no representan condiciones tipicas, o el denominador de normalizacion esta sobreescalado respecto a las magnitudes reales de produccion.')
    p.body('Fix pendiente: Recolectar >= 500 ciclos de Phi en produccion con log_only=true. Calibrar phi_watch hacia abajo (ej. 0.45) o recalibrar los pesos internos.')
    p.body('Estado actual: ews_config.enabled = false, log_only = true. El modulo calcula Phi en cada tick pero solo lo registra — no bloquea ni modifica sizing.')

    # ══════════════════════════════════════════════════════════════════════════
    # SECCION 6
    # ══════════════════════════════════════════════════════════════════════════
    p.section('6', 'GESTION DE RIESGO')

    p.h2('6.1  Los 16+ Gates de evaluate_entry()')
    p.table(
        ['Gate', 'Nombre', 'Verifica', 'Condicion de Rechazo'],
        [
            ['0', 'Blacklist', 'Lista negra de simbolos', 'Simbolo en blacklist → REJECT'],
            ['1', 'Paused', 'Circuit breaker activo', '3 perdidas consecutivas → pausa 2h'],
            ['2', 'DailyLoss', 'Perdida diaria global', 'Perdida >= 5% del capital → pausa 24h'],
            ['3', 'Drawdown', 'Drawdown maximo sesion', 'Drawdown >= 8% → pausa 4h'],
            ['4', 'MaxTrades', 'Posiciones simultaneas', 'trades_abiertos >= max_dinamico → REJECT'],
            ['5', 'Capital', 'Capital disponible', 'Capital desplegado >= 50% total → REJECT'],
            ['6', 'Direction', 'Direccion LONG/SHORT', 'MomDir no alineado con direccion → REJECT'],
            ['6.5', 'Markov', 'Historial transiciones WW/WL/LW/LL', 'Ajusta sizing +-20-40% (no rechaza)'],
            ['7', 'Streak', 'Apariciones consecutivas del simbolo', 'streak < streak_min → REJECT'],
            ['7b', 'BEAR Filter', 'Market phase BTC vs MA200', 'Si BEAR y señal debil → REJECT (DESHABILITADO)'],
            ['8', 'MomDir', 'Direccion del momentum', 'Momentum contrario a direccion → REJECT'],
            ['9', 'var24h', 'Variacion 24h en rango', 'var24h fuera de rango configurado → REJECT'],
            ['10', 'BS Ratio', 'Buy/Sell taker ratio', 'buy_ratio < minimo configurado → REJECT'],
            ['10b', 'Funding', 'Tasa de financiamiento', 'Funding rate extremo contrario → REJECT'],
            ['10c', 'Pipeline', 'Clasificacion del par A/B/C', 'Par en Pipeline C (vetado) → REJECT'],
            ['11', 'Jens Score', 'Score de calidad (jens_score.py)', 'Jens < jens_threshold → REJECT'],
            ['12b', 'ODE G*', 'Energia minima del sistema', 'G* < 0.005 → REJECT'],
            ['12c', 'EWS Phi', 'Señal de bifurcacion Phi', 'Phi < phi_watch — LOG-ONLY, no rechaza'],
            ['12', 'Volume', 'Volumen minimo en USD', 'Volumen < minimo → REJECT'],
            ['13', 'RR', 'Risk/Reward ratio minimo', 'RR calculado < 1.5 → REJECT'],
            ['13.5', 'P(TP1)', 'Probabilidad minima de alcanzar TP1', 'P(TP1) estimada < umbral → REJECT'],
            ['14', 'MacroFilter', 'CandlePatternAI + tendencia 1d', 'Patron bajista confirmado → REJECT'],
            ['15', 'Sizing', 'Kelly fraction + ajustes', 'qty calculada < minimo viable → REJECT'],
            ['16', 'Leverage', 'Leverage optimo por regimen', 'Leverage > limite → ajusta o REJECT'],
        ],
        col_widths=[10, 26, 64, 74], small=True
    )

    p.h2('6.2  Formula de Kelly Fraction')
    p.code([
        '# Quarter-Kelly con updates bayesianos por simbolo',
        'f = (p * b - (1 - p)) / b',
        '# p = win_rate historico del simbolo/señal (de calibration.json)',
        '# b = rr_real historico',
        '# f_aplicado = f / 4   (Quarter-Kelly para reducir drawdown)',
        '',
        '# Valores actuales (calibration.json produccion):',
        'MOMENTUM_BUILD:  f=0.005,  WR=35.3%',
        'ACCUMULATION:    f=0.005,  WR=35.1%',
        'HIGH_PROB_PUMP:  f=0.005,  WR=36.4%',
        'win_rate global: 0.367       rr_real global: 1.7808',
        'kelly_fraction:  0.01        expectancy:     0.025 (% del riesgo)',
    ])

    p.h2('6.3  Sizing Final de Posicion')
    p.code([
        '# Paso 1: Risk en USDT',
        'risk_usdt = capital * kelly_f',
        '',
        '# Paso 2: Cantidad inicial',
        'qty = risk_usdt / sl_dist_precio',
        '',
        '# Paso 3: Ajuste multi-factor',
        'sizing_final = min(ode_sizing, ews_sizing, diferida_sizing) * signal_sizing',
        '# signal_sizing: HIGH_PROB_PUMP=0.60, ACCUMULATION/MOM_BUILD=1.00',
        '# ode_sizing: 0.3 / 0.6 / 1.0 segun nivel de G*',
        '',
        '# Paso 4: Cap de capital (minimo de tres limites)',
        'usdt_final = min(qty * price * regime_factor,',
        '                 capital * cap_pct,',
        '                 capital_free * 0.95)',
    ])

    p.h2('6.4  Stop Loss Dinamico por Regimen ATR')
    p.table(
        ['Regimen', 'Condicion', 'Mult. SL', 'SL calculado'],
        [
            ['EXTREME', 'ATR% > 5%', '2.5', 'entry +/- 2.5 x ATR'],
            ['HIGH', 'ATR% > 3%', '2.0', 'entry +/- 2.0 x ATR'],
            ['NORMAL', 'ATR% > 1%', '1.5', 'entry +/- 1.5 x ATR'],
            ['LOW', 'ATR% <= 1%', '2.5', 'entry +/- 2.5 x ATR  (margen ampliado para evitar SL prematuro)'],
        ],
        col_widths=[22, 26, 20, 106], small=True
    )

    p.h2('6.5  Take Profits Escalonados')
    p.table(
        ['Nivel', 'Multiplicador ATR', 'Cierre Parcial', 'Parametro calibration.json'],
        [
            ['TP1', '2.5 x ATR desde entry', '40% de la posicion', 'TP1_ATR_MULT = 2.5'],
            ['TP2', '4.5 x ATR desde entry', '35% de la posicion restante', 'TP2_ATR_MULT = 4.5'],
            ['TP3', '8.0 x ATR desde entry', '25% final (cierre total)', 'TP3_ATR_MULT = 8.0'],
        ],
        col_widths=[16, 46, 52, 60], small=True
    )

    p.h2('6.6  Condiciones de Salida Adicionales')
    p.table(
        ['Salida', 'Condicion de activacion', 'Prioridad'],
        [
            ['SL (Stop Loss)', 'Precio toca el stop loss calculado', '1 (maxima)'],
            ['MAX_TIME', 'LONG > 4h / SHORT > 2h sin cierre', '2'],
            ['NO_PROGRESS', '45 min sin avance > 25% hacia TP1', '3'],
            ['TP1 / TP2 / TP3', 'Precio toca nivel objetivo (cierre escalonado)', '4-6'],
            ['Trailing Stop', '1.5 x ATR bajo max_price_seen — se activa post-TP1', '7'],
            ['MOM_REVERSAL', '2 velas de confirmacion de giro de momentum', '8'],
            ['TP_DIN', 'Zonas de TP dinamicas calculadas en vivo', '9'],
            ['EV_SUPERIOR', 'Oportunidad de mayor EV disponible detectada', '10'],
            ['ATR_TIMEOUT', 'Volatilidad cae a minimos sin progreso sostenido', '11'],
        ],
        col_widths=[36, 100, 38], small=True
    )

    p.h2('6.7  Circuit Breakers del Sistema')
    p.table(
        ['Condicion', 'Accion', 'Duracion'],
        [
            ['3 perdidas consecutivas', 'Pausa total de nuevas entradas', '2 horas'],
            ['Perdida diaria >= 5% del capital', 'Pausa total de nuevas entradas', '24 horas'],
            ['Drawdown >= 8%', 'Pausa total de nuevas entradas', '4 horas'],
            ['3 ciclos negativos Pool A consecutivos', 'Pausa solo Pool A', '15 minutos'],
            ['5 errores consecutivos en basket monitor', 'Cierre forzado del basket', 'Inmediato'],
        ],
        col_widths=[72, 58, 44], small=True
    )

    p.h2('6.8  Markov Sizing (Gate 6.5)')
    p.code([
        '# Por simbolo: matriz de transicion con 4 estados',
        '# WW (gano → gano)  WL (gano → perdio)',
        '# LW (perdio → gano) LL (perdio → perdio)',
        '',
        '# Ejemplo ETH/USDT (n=39 trades):',
        '# WW=0.60, WL=0.40, LW=0.261, LL=0.739',
        '',
        '# Ajuste de sizing:',
        'if last == WIN  and P(WW) > 0.55:  sizing *= 1.20   # +20%',
        'if last == WIN  and P(WL) > 0.55:  sizing *= 0.80   # -20%',
        'if last == LOSS and P(LL) > 0.65:  sizing *= 0.60   # -40%',
    ])

    # ══════════════════════════════════════════════════════════════════════════
    # SECCION 7
    # ══════════════════════════════════════════════════════════════════════════
    p.section('7', 'CALIBRATION.JSON')

    p.h2('7.1  Metadatos Globales')
    p.table(
        ['Clave', 'Valor (produccion)', 'Descripcion'],
        [
            ['ts', '2026-04-04T00:30:41', 'Timestamp de ultima calibracion'],
            ['n_trades', '2,139 (prod) / 142,374 (outer)', 'Trades usados para calibrar'],
            ['win_rate', '0.367', 'Win rate global historico'],
            ['rr_real', '1.7808', 'Risk/Reward real promedio'],
            ['kelly_fraction', '0.01', 'Kelly fraccion global aplicada'],
            ['leverage_optimo', '1', 'Leverage optimo calculado'],
            ['expectancy', '0.025', 'EV por trade en % del riesgo'],
        ],
        col_widths=[40, 58, 76], small=True
    )

    p.h2('7.2  Pesos del Score')
    p.code([
        '"pesos": {',
        '    "M":  0.1498,   // peso momentum             rango valido: 0.05-0.35',
        '    "V":  0.1740,   // peso volumen relativo      rango: 0.10-0.30',
        '    "A":  0.1997,   // peso compresion ATR        rango: 0.15-0.40',
        '    "E":  0.1713,   // peso energia dZdt          rango: 0.10-0.30',
        '    "MA": 0.3051    // peso alineacion MA         rango: 0.20-0.50',
        '}',
        '// RESTRICCION: suma de pesos = 1.0',
        '// Modificar: editar valores + correr synthetic_test.py para validar',
    ])

    p.h2('7.3  Kelly por Señal')
    p.code([
        '"kelly_por_señal": {',
        '    "MOMENTUM_BUILD":  { "f": 0.005, "WR": 0.353 },',
        '    "ACCUMULATION":    { "f": 0.005, "WR": 0.351 },',
        '    "HIGH_PROB_PUMP":  { "f": 0.005, "WR": 0.364 }',
        '}',
        '// f: fraccion de capital en riesgo por trade',
        '// Aumentar f mejora ganancias pero aumenta drawdown proporcionalmente',
    ])

    p.h2('7.4  ODE Config')
    p.code([
        '"ode_config": {',
        '    "enabled":       true,   // activa Gate 12b (false = G* no filtra)',
        '    "G_star_min":    0.005,  // umbral minimo → por debajo: REJECT',
        '    "G_star_weak":   0.010,  // umbral debil  → sizing_weak aplica',
        '    "G_star_strong": 0.020,  // umbral fuerte → sizing_strong aplica',
        '    "sizing_weak":   0.3,    // 30% sizing si G* en [min, weak)',
        '    "sizing_medium": 0.6,    // 60% sizing si G* en [weak, strong)',
        '    "sizing_strong": 1.0     // 100% sizing si G* >= strong',
        '}',
    ])

    p.h2('7.5  EWS Config')
    p.code([
        '"ews_config": {',
        '    "enabled":           false,  // false = Gate 12c desactivado',
        '    "log_only":          true,   // calcula pero no bloquea entradas',
        '    "phi_prepump":       0.65,   // umbral bifurcacion inminente',
        '    "phi_watch":         0.55,   // umbral vigilancia',
        '    "sizing_prepump":    1.0,',
        '    "sizing_watch":      0.5,',
        '    "ganancia_sigmoide": 4.0     // pendiente sigmoide — mayor = mas binario',
        '}',
        '// No activar antes de confirmar Phi_max > 0.50 en produccion',
    ])

    p.h2('7.6  Entrada Diferida')
    p.code([
        '"entrada_diferida": {',
        '    "enabled":         false,',
        '    "log_only":        true,',
        '    "gap_velas":       8,         // velas de retraso post-deteccion',
        '    "sizing_inicial":  0.50,      // 50% del sizing normal',
        '    "max_caida_pct":   0.03,      // cancela si cae >3% desde deteccion',
        '    "señales_validas": ["ACCUMULATION", "MOMENTUM_BUILD"],',
        '    "cancelar_si":     ["HIGH_PROB_PUMP"]',
        '}',
    ])

    p.h2('7.7  TP Multipliers')
    p.code([
        '"TP1_ATR_MULT": 2.5,   // rango valido: 1.5-4.0',
        '"TP2_ATR_MULT": 4.5,   // debe ser > TP1_ATR_MULT',
        '"TP3_ATR_MULT": 8.0,   // debe ser > TP2_ATR_MULT',
    ])

    p.h2('7.8  Matrices Markov (27 simbolos en produccion)')
    p.code([
        '"markov_transitions": {',
        '    "ETH/USDT":   { "WW":0.600, "WL":0.400, "LW":0.261, "LL":0.739, "n":39  },',
        '    "SYNTH/USDT": { "WW":0.696, "WL":0.304, "LW":0.355, "LL":0.645, "n":478 },',
        '    // ... 25 simbolos adicionales ...',
        '}',
        '// n = numero de trades usados para calcular la matriz',
        '// Actualizados por binance_calibrator.py cada 6 horas (T8)',
    ])

    p.h2('7.9  Precision P(TP1) por Bucket')
    p.table(
        ['p_estimada', 'p_real', 'n_trades', 'Sesgo (p_real - p_est)'],
        [
            ['0.3', '0.077', '26', '-0.223 (sobreestimacion severa)'],
            ['0.4', '0.330', '1,062', '-0.070 (leve)'],
            ['0.5', '0.154', '1,051', '-0.346 (sobreestimacion severa)'],
        ],
        col_widths=[28, 22, 28, 96], small=True
    )
    p.body('ATENCION: Todos los buckets tienen sesgo negativo — el modelo sobreestima sistematicamente la probabilidad de alcanzar TP1. Ver Seccion 8, Problema 6.')

    p.h2('7.10  PnL por Hora UTC')
    p.body('Mejores horas (PnL medio menos negativo): 17:00, 19:00, 00:00 UTC')
    p.body('Peores horas (PnL medio mas negativo): 11:00, 01:00, 10:00 UTC')
    p.body('Actualmente solo usadas por stats_engine para analisis de patrones — no bloquean trades.')

    # ══════════════════════════════════════════════════════════════════════════
    # SECCION 8
    # ══════════════════════════════════════════════════════════════════════════
    p.section('8', 'PROBLEMAS CONOCIDOS Y DEUDA TECNICA')

    problemas = [
        {
            'num': 1, 'estado': 'ACTIVO', 'color': C_RED,
            'titulo': 'Performance — ~1 tick/s en scanner',
            'causa': 'El flujo original de _compute_ode_metrics() llamaba a open(calibration.json) en cada invocacion, ejecutandose ~50 veces por tick. Se implemento cache TTL=60s en _get_calib_full(), pero es necesario auditar que todas las rutas de codigo pasen por el cache y no lean el archivo directamente.',
            'fix': 'Verificar que ninguna funcion del scanner llame a open(calibration.json) directamente sin pasar por _get_calib_full().',
            'archivos': 'scanner/momentum_scanner.py',
        },
        {
            'num': 2, 'estado': 'RESUELTO', 'color': C_GREEN,
            'titulo': 'calibrator.py sobreescribia calibration.json',
            'causa': 'binance_calibrator.py (T8) sobrescribia todo calibration.json, perdiendo las claves manuales como ode_config, ews_config y entrada_diferida.',
            'fix': 'Lee las claves externas antes de escribir y las preserva. Backup automatico antes de cada escritura.',
            'archivos': 'trading/binance_calibrator.py',
        },
        {
            'num': 3, 'estado': 'LOG-ONLY', 'color': C_ORANGE,
            'titulo': 'EWS Phi_max = 0.487 < umbral watch (0.55)',
            'causa': 'La suma ponderada z de los 7 indicadores raramente supera 0.5 en datos historicos. Posible sobreescalado del denominador de normalizacion de cada indicador respecto a magnitudes reales.',
            'fix': 'Recolectar >= 500 ciclos de Phi en produccion con log_only=true. Calibrar phi_watch hacia abajo (ej. 0.45) o recalibrar los pesos internos de los 7 indicadores.',
            'archivos': 'scanner/momentum_scanner.py',
        },
        {
            'num': 4, 'estado': 'DESHABILITADO', 'color': C_ORANGE,
            'titulo': 'Gate 7b (BEAR Filter) deshabilitado',
            'causa': 'El filtro bloqueaba trades validos en mercados laterales. Lineas 508-511 de risk_engine.py comentadas. Test 4 de synthetic_test.py marcado como FAIL esperado.',
            'fix': 'Restaurar con _FALLOS_CONOCIDOS={10} (quitar el 4) y descomentar lineas 508-511 de risk_engine.py.',
            'archivos': 'trading/risk_engine.py',
        },
        {
            'num': 5, 'estado': 'DESACTIVADA', 'color': C_ORANGE,
            'titulo': 'Entrada diferida desactivada',
            'causa': 'Durante el backtest la entrada diferida producia peores resultados que la entrada inmediata. Test 10 de synthetic_test.py marcado como FAIL esperado.',
            'fix': 'entrada_diferida.enabled=true + añadir 10 a _FALLOS_CONOCIDOS en main_unified.py. Requiere validacion adicional con datos recientes.',
            'archivos': 'scanner/momentum_scanner.py, calibration.json',
        },
        {
            'num': 6, 'estado': 'CONOCIDO', 'color': C_RED,
            'titulo': 'P(TP1) sistematicamente sobreestimada',
            'causa': 'Todos los buckets de precision_ptp1 tienen sesgo negativo (-0.07 a -0.346). El Gate 13.5 aplica un filtro menos estricto de lo que deberia, permitiendo trades donde la probabilidad real de alcanzar TP1 es mucho menor que la estimada.',
            'fix': 'Recalibrar el modelo de P(TP1) con mas datos o ajustar el umbral del Gate 13.5 hacia arriba.',
            'archivos': 'trading/risk_engine.py, calibration.json',
        },
        {
            'num': 7, 'estado': 'CONOCIDO', 'color': C_ORANGE,
            'titulo': 'scan_history.csv crece sin limite',
            'causa': 'save_scan_to_history() hace append indefinidamente. load_streaks_from_history() procesa todo el archivo (O(N)) en cada scan. Con 1 scan/min durante 90 dias alcanza 130K+ lineas.',
            'fix': 'Truncar el CSV a los ultimos N dias (ej. 7 dias) al inicio de cada sesion.',
            'archivos': 'scanner/momentum_scanner.py',
        },
        {
            'num': 8, 'estado': 'RESUELTO', 'color': C_GREEN,
            'titulo': 'min_price_seen — Fix aplicado (WR 13% → 38%)',
            'causa': 'Variable min_price_seen no se inicializaba correctamente. Causaba que el trailing stop calculara desde el precio minimo incorrecto, activando SL prematuramente o demasiado tarde.',
            'fix': 'Inicializacion correcta en process_signal() al momento de abrir el trade.',
            'archivos': 'trading/paper_trader.py',
        },
        {
            'num': 9, 'estado': 'MONITOREADO', 'color': C_ORANGE,
            'titulo': 'API rate limit — riesgo de ban Binance',
            'causa': '~41,904 req/hora estimadas sobre un limite de 72,000 de Binance. Los picos de T3 (full_rescan: 146 simbolos x 8 calls) pueden causar burst momentaneo que supere el limite puntual.',
            'fix': 'Implementar rate limiter explicito con token bucket en live_mode.py.',
            'archivos': 'scanner/live_mode.py',
        },
        {
            'num': 10, 'estado': 'PENDIENTE', 'color': C_ORANGE,
            'titulo': 'HMM Regime en shadow mode sin validacion',
            'causa': 'Modelo HMM (T9, cada 1h) detecta estados BULL_TRENDING/LATERAL/BEAR pero los resultados no han sido correlacionados con outcomes de trades reales.',
            'fix': 'Evaluar correlacion entre estado HMM y outcome de trades en las siguientes 100 sesiones de produccion.',
            'archivos': 'scanner/live_mode.py, data/regime_detector.pkl',
        },
    ]

    for pr in problemas:
        p.h2(f'Problema {pr["num"]}: {pr["titulo"]}')
        p.set_x(18)
        p.set_font('Sans', 'B', 9)
        p.set_text_color(*pr['color'])
        p.cell(25, 5, f'Estado: {pr["estado"]}',
               new_x=XPos.LMARGIN, new_y=YPos.NEXT)
        p.kv('Causa', pr['causa'])
        p.kv('Fix', pr['fix'])
        p.kv('Archivos', pr['archivos'])
        p.spacer(2)

    # ══════════════════════════════════════════════════════════════════════════
    # SECCION 9
    # ══════════════════════════════════════════════════════════════════════════
    p.section('9', 'ROADMAP DE MEJORAS')

    p.h2('9.1  Estado de Todas las Mejoras Planificadas')
    p.table(
        ['Mejora', 'Estado', 'Impacto Confirmado / Pendiente'],
        [
            ['Fix min_price_seen', 'COMPLETADO', 'WR 13% → 38%'],
            ['Fix market_phase detection', 'COMPLETADO', 'BEAR filter activo en umbrales del scanner'],
            ['ODE Gate G*', 'ACTIVO', 'Filtra G*=0 en mercado plano — efectivo en produccion'],
            ['Fix calibrator.py sobreescritura', 'COMPLETADO', 'ode_config se preserva en cada recalibracion'],
            ['FIX E0 — streak en live mode', 'COMPLETADO', 'Gate 7 streak funciona correctamente en live'],
            ['FIX L3 — precio live vs scan', 'COMPLETADO', 'Entry price hasta 12x mas fresco'],
            ['FIX L5/F — pre-calentamiento df_1d', 'COMPLETADO', 'Elimina lag del primer scan del ciclo'],
            ['FIX A — procesado inmediato', 'COMPLETADO', 'Sin delay de batch de 19 simbolos'],
            ['FIX S1 — reversiones SHORT', 'COMPLETADO', 'Ciclo 60s evalua candidatos SHORT'],
            ['FIX C — Jenkins directo a process_signal', 'COMPLETADO', 'Resolucion 30s vs 60s para pumps parabolicos'],
            ['EWS Phi module', 'LOG-ONLY', 'Pendiente calibracion phi_watch con datos reales'],
            ['Entrada diferida (gap_velas=8)', 'DESACTIVADA', 'Pendiente validacion con mas datos'],
            ['BEAR Filter (Gate 7b)', 'DESHABILITADO', 'Pendiente evaluacion balance riesgo/beneficio'],
            ['Walk-forward validation', '1 CICLO', 'Necesita EV positiva sostenida para mas ciclos'],
            ['Monte Carlo stress test', 'PENDIENTE', 'Baja prioridad actual'],
            ['Live trader implementation', 'PLACEHOLDER', 'Requiere 2+ semanas paper + WR>=55% + PF>=1.5'],
            ['Rate limiter explicito API Binance', 'PENDIENTE', 'Prevencion de ban por burst en T3'],
            ['Truncado scan_history.csv', 'PENDIENTE', 'Prevencion de degradacion performance largo plazo'],
            ['Calibracion phi_watch (EWS)', 'PENDIENTE', '500+ ciclos de produccion en log_only primero'],
            ['HMM Regime activacion', 'PENDIENTE', '100+ sesiones de validacion primero'],
        ],
        col_widths=[74, 28, 72], small=True
    )

    # ══════════════════════════════════════════════════════════════════════════
    # SECCION 10
    # ══════════════════════════════════════════════════════════════════════════
    p.section('10', 'GUIA DE OPERACION')

    p.h2('10.1  Antes de Cada Backtest o Sesion Live')
    p.code([
        '# Paso 1: correr la suite de tests',
        'python synthetic_test.py',
        '',
        '# Resultado minimo aceptable: 13/15 PASS',
        '# FAILs actualmente esperados: Test 4 (BEAR) y Test 10 (Diferida)',
        '# Si falla algo distinto a esos dos → INVESTIGAR antes de continuar',
        '',
        '# Paso 2: verificar claves obligatorias en calibration.json',
        '# - "pesos"           con M, V, A, E, MA',
        '# - "ode_config"      con enabled, G_star_min, G_star_weak, G_star_strong',
        '# - "ews_config"      con enabled=false, log_only=true',
        '# - "entrada_diferida"con enabled=false',
        '# - "TP1_ATR_MULT", "TP2_ATR_MULT", "TP3_ATR_MULT"',
        '',
        '# Paso 3: verificar backup disponible',
        '# calibration_backup_YYYYMMDD_HHMMSS.json debe existir',
        '# En caso de corrupcion → restaurar desde backup mas reciente',
    ])

    p.h2('10.2  Para Cambiar un Parametro de Calibracion')
    p.code([
        '# 1. Editar valor en calibration.json',
        '#    (el bot usa TTL=60s → pick-up automatico sin reiniciar)',
        '',
        '# 2. Correr tests',
        'python synthetic_test.py',
        '',
        '# 3. Evaluar resultado:',
        '#    Test que antes pasaba ahora falla → efecto secundario → REVERTIR',
        '#    Test falla por cambio intencional → aceptar y documentar',
        '',
        '# 4. Solo si >= 13/15 → correr backtest completo',
        'python run_backtest_full.py',
        '',
        '# 5. Comparar metricas clave:',
        '#    Win Rate (baseline: 36.7%)',
        '#    PnL total vs sesiones anteriores',
        '#    Max Drawdown (limite: 10%)',
    ])

    p.h2('10.3  Calibracion Automatica (synthetic_test.py)')
    p.code([
        '# Solo calibrar (no aplica cambios a calibration.json):',
        'python synthetic_test.py --calibrate',
        '',
        '# Calibrar y validar con 3 seeds (42, 123, 777):',
        'python synthetic_test.py --validate',
        '# Criterio: tasa_exito >= 67% (2 de 3 seeds deben pasar)',
        '',
        '# Calibrar + validar + aplicar a calibration.json:',
        'python synthetic_test.py --apply-params',
        '# → Crea backup automatico antes de escribir',
        '# → Los pesos resultantes se normalizan a suma=1.0',
        '',
        '# Correr solo un test especifico:',
        'python synthetic_test.py -t 7    # Solo Test 7: ODE energy filter',
        'python synthetic_test.py -t 15   # Solo Test 15: EV positiva (test maestro)',
    ])

    p.h2('10.4  Para Reactivar Componentes Deshabilitados')
    p.h3('BEAR Filter (Gate 7b)')
    p.code([
        '# 1. En trading/risk_engine.py: descomentar lineas 508-511',
        '# 2. En main_unified.py:',
        '_FALLOS_CONOCIDOS = {10}    # quitar el 4',
        '# 3. Correr: python synthetic_test.py',
        '#    → debe dar 14/15 PASS (solo Test 10 FAIL)',
    ])
    p.h3('EWS Gate (Gate 12c)')
    p.code([
        '# PREREQUISITO: >= 500 ciclos en log_only=true, Phi_max documentado > 0.50',
        '# En calibration.json:',
        '"ews_config": {',
        '    "enabled":  true,',
        '    "log_only": false,',
        '    "phi_watch": 0.45    // SOLO si Phi_max > 0.50 en produccion',
        '}',
    ])
    p.h3('Entrada Diferida')
    p.code([
        '# En calibration.json:',
        '"entrada_diferida": { "enabled": true, "log_only": false }',
        '# En main_unified.py:',
        '_FALLOS_CONOCIDOS = {4, 10}    # añadir 10',
        '# PREREQUISITO: validacion adicional de EV positiva con datos recientes',
    ])

    p.h2('10.5  Dashboards del Live Mode (Teclas)')
    p.table(
        ['Tecla', 'Vista', 'Cuando Usar'],
        [
            ['1', 'TRADING', 'Vista principal — ranking de mercado con scores y señales'],
            ['2', 'P&D DETECTOR', 'Cuando hay pumps anomalos o actividad sospechosa'],
            ['3', 'PAPER TRADING', 'Revisar posiciones abiertas, rechazos y motivos'],
            ['4', 'JENKINS', 'Detectar fuerzas parabolicas activas (fuerza_v >= 2.5)'],
            ['5', 'ESTADISTICA', 'Revisar salud: WR, PF, drawdown, health score'],
            ['6', 'IA', 'CandlePatternAI scores + log reciente del macro filter'],
            ['7', 'PTC', 'Estado del basket Pool A + capital por pool'],
            ['8', 'LIFECYCLE', 'Ciclo de vida de posiciones individuales'],
            ['9', 'DECISIONS', 'Log de decisiones del risk engine (gates fallidos)'],
            ['0', 'DIAGNOSTICO', 'Debug de modulos internos del sistema'],
            ['Q', 'Salir', 'Cierra sesion, preserva posiciones abiertas para proxima sesion'],
            ['X', 'Cerrar todo', 'Cierre forzado de todas las posiciones a precio de mercado'],
            ['R', 'Reset', 'Recarga codigo en caliente sin reiniciar el proceso'],
        ],
        col_widths=[15, 30, 129], small=True
    )

    p.h2('10.6  Criterios para Pasar a Live Trader')
    p.code([
        'ready_for_live = (',
        '    paper_weeks      >= 2      and   # minimo 2 semanas de paper trading',
        '    win_rate         >= 55.0   and   # WR >= 55%',
        '    profit_factor    >= 1.5    and   # PF >= 1.5',
        '    max_drawdown_pct <= 10.0   and   # MaxDD <= 10%',
        '    total_trades     >= 20           # minimo 20 trades cerrados',
        ')',
        '# Si todas las condiciones se cumplen:',
        '# → Activar trading/live_trader.py',
        '# → Actualmente lanza NotImplementedError — requiere implementacion completa',
    ])

    p.h2('10.7  Lista de Tests (synthetic_test.py)')
    p.table(
        ['#', 'Nombre', 'Que Verifica', 'Estado Esperado'],
        [
            ['1', 'Accumulation detection', 'Deteccion correcta en fase FLAT', 'PASS'],
            ['2', 'Entry timing', 'Entrada en FLAT/CARGA antes del PUMP', 'PASS'],
            ['3', 'SL width', 'Dip 1.6% con ATR 1.5% no activa SL', 'PASS'],
            ['4', 'Market phase BEAR', 'Gate 7b BEAR filter activo', 'FAIL esperado'],
            ['5', 'Trailing stop', 'Proteccion de ganancias en distribucion', 'PASS'],
            ['6', 'Circuit breaker', '3 SLs consecutivos activan pausa 2h', 'PASS'],
            ['7', 'ODE energy filter', 'G* < G_star_min rechaza en mercado plano', 'PASS'],
            ['8', 'Trade structure', 'Calibracion de estructura RR del trade', 'PASS'],
            ['9', 'EWS pre-pump', 'Phi FLAT vs CARGA (log-only, no bloquea)', 'PASS'],
            ['10', 'Deferred entry', 'Entrada diferida T-2 (gap_velas=8)', 'FAIL esperado'],
            ['11', 'G* calibration', 'G* lee calibration.json correctamente', 'PASS'],
            ['12', 'EWS rejection', 'EWS rechaza correctamente sin momentum', 'PASS'],
            ['13', 'HPP sizing', 'HPP=60% sizing vs ACCUM=100%', 'PASS'],
            ['14', 'Gates BT15', 'ODE activo + EWS log-only + Diferida OFF', 'PASS'],
            ['15', 'EV positiva', 'PnL > 0 en ciclo FLAT→PUMP (test maestro)', 'PASS'],
        ],
        col_widths=[9, 38, 96, 31], small=True
    )


# ══════════════════════════════════════════════════════════════════════════════
if __name__ == '__main__':
    pdf = PDF()
    pdf.set_title('Documentacion Tecnica — Crypto Dynamic Model Bot')
    pdf.set_author('Claude Code')
    build(pdf)
    pdf.output(OUTPUT)
    print(f'PDF generado: {OUTPUT}')
    print(f'Paginas: {pdf.page}')
