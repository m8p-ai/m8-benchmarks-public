import json
import requests
import sys
import unittest
import argparse
import math
from time import gmtime, strftime
import traceback
from pathlib import Path
import json
import os
import re
import subprocess

PNEWLINE="<<<NL>>"
EXEC_TIMES = 3
DIM_SIZE = 367
MODEL_NAME = ""

from m8_client import M8

def parse_time_string(s):
    # Use regex to find all sequences of digits
    # \d+ matches one or more digits
    matches = re.findall(r'\d+', s)
    
    # Convert the list of strings to a tuple of integers
    if len(matches) >= 2:
        return (int(matches[0]), int(matches[1]))
    return None

def sanitize(content):
    # safe_prompt = content
    safe_prompt = content.replace("\\n", PNEWLINE)
    safe_prompt = safe_prompt.replace("\n", PNEWLINE)
    safe_prompt = safe_prompt.replace("\t", "")
    safe_prompt = safe_prompt.replace("\\t", "")
    safe_prompt = safe_prompt.replace("<", "")
    safe_prompt = safe_prompt.replace(">", "")
    return safe_prompt

PORT="8090"
API_BASE_URL = "http://127.0.0.1:"+PORT
DEFAULT_HOST = "http://127.0.0.1:"+PORT
CHAT_ENDPOINT = f"{API_BASE_URL}/v1/chat/completions"
HEALTH_ENDPOINT = f"{API_BASE_URL}/health"  # Standard llama.cpp health check
DETAILS_ENDPOINT = f"{API_BASE_URL}/props"  # Standard llama.cpp health check

GENERATION_CONFIG = {
    "temperature": 0.1,  # Low temp for consistent testing
    "max_tokens": -1,
    "stream": False
}

def format_size(size_in_bytes):
    """
    Converts a number of bytes into a human-readable format (B, KB, MB, GB, TB).
    """
    # 1024 is the standard binary multiplier (2^10)
    # If you prefer decimal (1000), change this to 1000.
    power = 1024
    n = 0
    power_labels = {0: 'B', 1: 'KB', 2: 'MB', 3: 'GB', 4: 'TB'}
    
    # Loop to divide by 1024 until the number is small enough
    while size_in_bytes >= power and n < 4:
        size_in_bytes /= power
        n += 1
        
    return f"{size_in_bytes:.2f} {power_labels[n]}"

def get_file_size_readable(file_path):
    """
    Uses os.stat to get file size and returns a human-readable string.
    """
    try:
        # os.stat() returns a structure containing file attributes
        file_stats = os.stat(file_path)
        
        # st_size is the size of the file in bytes
        actual_size = file_stats.st_size
        
        return format_size(actual_size)
        
    except FileNotFoundError:
        return "Error: File not found."
    except PermissionError:
        return "Error: Permission denied."
    except Exception as e:
        return f"Error: {e}"

def get_lscpu_json():
    """
    Executes the linux 'lscpu' command and returns the output as a JSON string.
    """
    try:
        # Run lscpu with the -J flag to request JSON output directly
        # capture_output=True grabs stdout/stderr, text=True returns strings instead of bytes
        result = subprocess.run(['lscpu', '-J'], capture_output=True, text=True, check=True)
        # The output is already JSON, but we parse and dump it again 
        # to ensure it's valid and formatted consistently.
        data = json.loads(result.stdout)
        if data.get('lscpu'):
            ary = data['lscpu']
            dic = {}
            for R in ary:
                dic[R['field']] = R['data']
            return dic
        return data

    except FileNotFoundError:
        return json.dumps({
            "error": "Command 'lscpu' not found. This script must be run on a Linux system."
        })
    except subprocess.CalledProcessError as e:
        return json.dumps({
            "error": f"Error executing lscpu: {e}"
        })
    except json.JSONDecodeError:
        # Fallback for older lscpu versions that don't support -J or output invalid data
        return json.dumps({
            "error": "Failed to decode JSON. Your version of lscpu might be too old to support the -J flag."
        })

class MetricsAggregator:
    def __init__(self):
        self.samples = []

    def add(self, metrics):
        """Ingest a single metrics dictionary."""
        # Calculate derived metrics immediately so we can track them too
        total_latency = metrics.get('search_q', 0)
        
        # Store a simplified object with the fields we care about
        clean_sample = {
            'search_q' : metrics.get('search_q', 0),
            'latency_total': total_latency,
            # 'tps': metrics.get('predicted_per_second', 0),
            # 'latency_gen': metrics.get('predicted_ms', 0),
            # 'latency_prompt': metrics.get('prompt_ms', 0),
            # 'tokens_gen': metrics.get('predicted_n', 0)
        }
        self.samples.append(clean_sample)

    def _calculate_stats(self, key):
        """Helper to calculate min, max, avg, p99 for a specific key."""
        values = [s[key] for s in self.samples]
        if not values:
            return 0, 0, 0, 0
            
        values.sort()
        n = len(values)
        
        _min = values[0]
        _max = values[-1]
        _avg = sum(values) / n
        
        # P99 Calculation (Nearest Rank)
        p99_index = int(math.ceil(0.99 * n)) - 1
        _p99 = values[max(0, p99_index)]
        
        return _min, _max, _avg, _p99

    def print_summary(self):
        if not self.samples:
            print("No metrics collected.")

        print(f"\n{'METRIC':<20} | {'AVG (ms)':<10} | {'P99 (ms)':<10} | {'MIN (ms)':<10} | {'MAX (ms)':<10}")
        print("-" * 70)

        metrics_resp = []

        metrics_to_report = [
            ("Latency", 'latency_total', "ms"),
            # ("Search/Sec (Speed)", 'search_q', "ms"),
            # ("Latency (Gen)", 'latency_gen', "ms"),
            # ("Latency (Prompt)", 'latency_prompt', "ms"),
            # ("Tokens Generated", 'tokens_gen', "")
        ]

        for label, key, unit in metrics_to_report:
            _min, _max, _avg, _p99 = self._calculate_stats(key)
            
            # Formatting: 2 decimal places
            row = (
                f"{label:<20} | "
                f"{_avg:<10.2f} | "
                f"{_p99:<10.2f} | "
                f"{_min:<10.2f} | "
                f"{_max:<10.2f} "
            )
            print(row)

            metrics_resp.append({
                'label' : label,
                'key' : key,
                'avg' : _avg,
                'min' : _min,
                'max' : _max,
                'p99' : _p99,
            })

        print("-" * 70)
        print(f"Total Requests: {len(self.samples)}")
        try:
            # 1000 ms / 23.64
            if _avg>0:
                tmx = 1000 / _avg
            print(f"TPS: {tmx:<10.2f}")
        except: pass

        return metrics_resp


def init_vector_db(host, sessionId, name, dimSize, max_elements=100, M=149, ef_const=300):
    SCRIPT = """
# assertnil <r1>
store <r1> Loading
vdb_instance {name} dim={dimSize} max_elements={max_elements} M={MVAL} ef_construction={ef_const}
## Main Tools
store <t1> estrutura de campos do modelo res.partner - {"function":"execute_odoo_command","arguments":{"model": "res.partner"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[res.partner] - estrutura de campos do modelo res.partner

store <t1> lista e filtro de leads/oportunidades {"function":"execute_odoo_command","arguments":{"command": "search_read"}}  
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[search_read]  - lista e filtro de leads/oportunidades 

store <t1> ordem de venda {"function":"execute_odoo_command","arguments":{"model": "sale.order"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[sale.order] - ordem de venda

store <t1> lista de preço produtos {"function":"execute_odoo_command","arguments":{"model": "product.template"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[product.template] -  lista de preço produtos

store <t1> Atualizacao de Processo por email, notificacao, mensagem, chat, lembrete. {"function":"message_notify_user","arguments":{"title": "Atualizacao de Processo"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> message_notify_user[title] - Atualizacao de Processo por email, notificacao, mensagem, chat, lembrete.

store <t1> estrutura de campos do modelo res.partner - {"function":"execute_odoo_command","arguments":{"model": "res.partner"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[res.partner] - estrutura de campos do modelo res.partner

store <t1> lista e filtro de leads/oportunidades {"function":"execute_odoo_command","arguments":{"command": "search_read"}}  
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[search_read]  - lista e filtro de leads/oportunidades 

store <t1> ordem de venda {"function":"execute_odoo_command","arguments":{"model": "sale.order"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[sale.order] - ordem de venda

store <t1> lista de preço produtos {"function":"execute_odoo_command","arguments":{"model": "product.template"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[product.template] -  lista de preço produtos

store <t1> Atualizacao de Processo por email, notificacao, mensagem, chat, lembrete. {"function":"message_notify_user","arguments":{"title": "Atualizacao de Processo"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> message_notify_user[title] - Atualizacao de Processo por email, notificacao, mensagem, chat, lembrete.

store <t1> Notificacao de utilizadores por email, notificacao, mensagem, chat, lembrete. {"function":"message_notify_user","arguments":{"title": "Notificar"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> message_notify_user[title] -Notificacao de utilizador

store <t1> Atualizacao de Processo Asyncrono {"function":"message_notify_user","arguments":{"websocket": "Atualizacao de Processo via websocket"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> message_notify_user[websocket] - Atualizacao de Processo Asyncrono

store <t1> modelos ou modulos relacionados ao CRM {"function":"list_available_models","arguments": {"app_filter": "crm"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> list_available_models[crm] - modelos relacionados ao CRM

store <t1> leads e oportunidades {"function":"execute_odoo_command","arguments": {"model": "crm.lead"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[crm.lead] - leads e oportunidades

store <t1> Quais modelos relacionados com CRM estão disponíveis no sistema? {"function":"execute_odoo_command","arguments": {"model": "crm.lead"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> list_available_models[crm] - Quais modelos relacionados com CRM estão disponíveis no sistema?

store <t1> Preciso de ver a estrutura de campos do modelo 'res.partner' . {"function":"inspect_model_fields","arguments": {"model_name": "res.partner"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> inspect_model_fields[res.partner] - COnsulta de estrutura de 'res.partner'


store <t1> criar um novo lead no sistema {"function":"execute_odoo_command","arguments":{"model": "crm.lead", "method": "create"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[crm.lead] - criar um novo lead no sistema

store <t1> mostrar equipas de vendas {"function":"execute_odoo_command","arguments":{"model": "crm.team"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[crm.team] - mostrar equipas de vendas

store <t1> listar todos os clientes e parceiros {"function":"execute_odoo_command","arguments":{"model": "res.partner"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[res.partner] - listar todos os clientes e parceiros

store <t1> ver cotações enviadas {"function":"execute_odoo_command","arguments":{"model": "sale.order", "domain": [["state", "=", "sent"]]}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[sale.order] - ver cotações enviadas

store <t1> atividades agendadas no CRM {"function":"execute_odoo_command","arguments":{"model": "mail.activity"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[mail.activity] - atividades agendadas no CRM

store <t1> motivos de perda de oportunidades {"function":"execute_odoo_command","arguments":{"model": "crm.lost.reason"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[crm.lost.reason] - motivos de perda de oportunidades

store <t1> etapas do funil de vendas {"function":"execute_odoo_command","arguments":{"model": "crm.stage"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[crm.stage] - etapas do funil de vendas

store <t1> criar um novo contacto {"function":"execute_odoo_command","arguments":{"model": "res.partner", "method": "create"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[res.partner] - criar um novo contacto

store <t1> consultar stock atual de produtos {"function":"execute_odoo_command","arguments":{"model": "stock.quant"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[stock.quant] - consultar stock atual de produtos

store <t1> lista de variantes de produtos {"function":"execute_odoo_command","arguments":{"model": "product.product"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[product.product] - lista de variantes de produtos

store <t1> transferências de stock e entregas {"function":"execute_odoo_command","arguments":{"model": "stock.picking"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[stock.picking] - transferências de stock e entregas

store <t1> movimentos de stock detalhados {"function":"execute_odoo_command","arguments":{"model": "stock.move"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[stock.move] - movimentos de stock detalhados

store <t1> lista de armazéns configurados {"function":"execute_odoo_command","arguments":{"model": "stock.warehouse"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[stock.warehouse] - lista de armazéns configurados

store <t1> categorias de produtos internas {"function":"execute_odoo_command","arguments":{"model": "product.category"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[product.category] - categorias de produtos internas

store <t1> regras de reabastecimento de stock {"function":"execute_odoo_command","arguments":{"model": "stock.warehouse.orderpoint"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[stock.warehouse.orderpoint] - regras de reabastecimento de stock

store <t1> ver números de série e lotes {"function":"execute_odoo_command","arguments":{"model": "stock.lot"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[stock.lot] - ver números de série e lotes

store <t1> listar todas as faturas de clientes {"function":"execute_odoo_command","arguments":{"model": "account.move", "domain": [["move_type", "=", "out_invoice"]]}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[account.move] - listar todas as faturas de clientes

store <t1> ver faturas de fornecedores {"function":"execute_odoo_command","arguments":{"model": "account.move", "domain": [["move_type", "=", "in_invoice"]]}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[account.move] - ver faturas de fornecedores

store <t1> pagamentos registados no sistema {"function":"execute_odoo_command","arguments":{"model": "account.payment"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[account.payment] - pagamentos registados no sistema

store <t1> listar diários contabilísticos {"function":"execute_odoo_command","arguments":{"model": "account.journal"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[account.journal] - listar diários contabilísticos

store <t1> ver impostos configurados {"function":"execute_odoo_command","arguments":{"model": "account.tax"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[account.tax] - ver impostos configurados

store <t1> plano de contas e contas contabilísticas {"function":"execute_odoo_command","arguments":{"model": "account.account"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[account.account] - plano de contas e contas contabilísticas

store <t1> termos de pagamento disponíveis {"function":"execute_odoo_command","arguments":{"model": "account.payment.term"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[account.payment.term] - termos de pagamento disponíveis

store <t1> listar todos os projetos ativos {"function":"execute_odoo_command","arguments":{"model": "project.project"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[project.project] - listar todos os projetos ativos

store <t1> ver tarefas atribuídas a mim {"function":"execute_odoo_command","arguments":{"model": "project.task"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[project.task] - ver tarefas atribuídas a mim

store <t1> registos de horas nas folhas de horas {"function":"execute_odoo_command","arguments":{"model": "account.analytic.line"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[account.analytic.line] - registos de horas nas folhas de horas (timesheets)

store <t1> etapas das tarefas do projeto {"function":"execute_odoo_command","arguments":{"model": "project.task.type"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[project.task.type] - etapas das tarefas do projeto

store <t1> criar uma nova tarefa de projeto {"function":"execute_odoo_command","arguments":{"model": "project.task", "method": "create"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[project.task] - criar uma nova tarefa de projeto

store <t1> lista de funcionários da empresa {"function":"execute_odoo_command","arguments":{"model": "hr.employee"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[hr.employee] - lista de funcionários da empresa

store <t1> pedidos de férias e ausências {"function":"execute_odoo_command","arguments":{"model": "hr.leave"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[hr.leave] - pedidos de férias e ausências

store <t1> contratos de trabalho ativos {"function":"execute_odoo_command","arguments":{"model": "hr.contract"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[hr.contract] - contratos de trabalho ativos

store <t1> departamentos da empresa {"function":"execute_odoo_command","arguments":{"model": "hr.department"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[hr.department] - departamentos da empresa

store <t1> registos de presenças e ponto {"function":"execute_odoo_command","arguments":{"model": "hr.attendance"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[hr.attendance] - registos de presenças e ponto

store <t1> candidaturas de recrutamento {"function":"execute_odoo_command","arguments":{"model": "hr.applicant"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[hr.applicant] - candidaturas de recrutamento

store <t1> ordens de compra a fornecedores {"function":"execute_odoo_command","arguments":{"model": "purchase.order"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[purchase.order] - ordens de compra a fornecedores

store <t1> linhas de pedido de compra {"function":"execute_odoo_command","arguments":{"model": "purchase.order.line"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[purchase.order.line] - linhas de pedido de compra

store <t1> requisições de compra em rascunho {"function":"execute_odoo_command","arguments":{"model": "purchase.order", "domain": [["state", "=", "draft"]]}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[purchase.order] - requisições de compra em rascunho

store <t1> ordens de fabrico e produção {"function":"execute_odoo_command","arguments":{"model": "mrp.production"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[mrp.production] - ordens de fabrico e produção

store <t1> listas de materiais BOM {"function":"execute_odoo_command","arguments":{"model": "mrp.bom"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[mrp.bom] - listas de materiais BOM

store <t1> pedidos de manutenção de equipamentos {"function":"execute_odoo_command","arguments":{"model": "maintenance.request"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[maintenance.request] - pedidos de manutenção de equipamentos

store <t1> lista de equipamentos e máquinas {"function":"execute_odoo_command","arguments":{"model": "maintenance.equipment"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[maintenance.equipment] - lista de equipamentos e máquinas

store <t1> lista de utilizadores do sistema {"function":"execute_odoo_command","arguments":{"model": "res.users"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[res.users] - lista de utilizadores do sistema

store <t1> ver detalhes da empresa atual {"function":"execute_odoo_command","arguments":{"model": "res.company"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[res.company] - ver detalhes da empresa atual

store <t1> estrutura de campos das faturas {"function":"inspect_model_fields","arguments":{"model_name": "account.move"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> inspect_model_fields[account.move] - estrutura de campos das faturas

store <t1> estrutura de campos das ordens de venda {"function":"inspect_model_fields","arguments":{"model_name": "sale.order"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> inspect_model_fields[sale.order] - estrutura de campos das ordens de venda

store <t1> quais modelos relacionados com contabilidade existem? {"function":"list_available_models","arguments":{"app_filter": "account"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> list_available_models[account] - quais modelos relacionados com contabilidade existem?

store <t1> quais modelos de inventário e stock existem? {"function":"list_available_models","arguments":{"app_filter": "stock"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> list_available_models[stock] - quais modelos de inventário e stock existem?

store <t1> Mensagem de erro crítico para o utilizador {"function":"message_notify_user","arguments":{"title": "Erro Critico", "type": "error"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> message_notify_user[title] - Mensagem de erro crítico para o utilizador

store <t1> Notificação de sucesso de operação {"function":"message_notify_user","arguments":{"title": "Sucesso", "type": "success"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> message_notify_user[title] - Notificação de sucesso de operação

store <t1> Enviar sinal de progresso via socket {"function":"message_notify_user","arguments":{"websocket": "progress_update"}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> message_notify_user[websocket] - Enviar sinal de progresso via socket

store <t1> resumo dos leads qualificados {"function":"execute_odoo_command[crm.lead.qualified]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[crm.lead.qualified] - resumo dos leads qualificados

store <t1> oportunidades estão paradas {"function":"execute_odoo_command[crm.opportunity]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[crm.opportunity.frozen] - oportunidades paradas 

store <t1> Criar lead/oportunidade {"function":"execute_odoo_command[crm.lead]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[crm.lead] - Criar lead/oportunidade

store <t1> motivos de perda {"function":"execute_odoo_command[sales.lost]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[sales.lost] - motivos de perda

store <t1> ordens de venda em estado {"function":"execute_odoo_command[sales.move]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[sales.move] - ordens de venda em estado

store <t1> total de vendas confirmadas {"function":"execute_odoo_command[account.move]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[confirmed.sales] - total de vendas confirmadas

store <t1> cria cotação cliente {"function":"execute_odoo_command[customer.quotation]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[customer.quotation] - cria cotação cliente

store <t1> últimas vendas do vendedor {"function":"execute_odoo_command[seller.order]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[seller.order] - últimas vendas do vendedor

store <t1> preço de venda e custo {"function":"execute_odoo_command[inventory]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[inventory] - preço de venda e custo

store <t1> unidades do produto {"function":"execute_odoo_command[inventory]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[inventory] unidades do produto

store <t1> produtos com stock abaixo {"function":"execute_odoo_command[inventory]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[inventory-low] - produtos com stock abaixo

store <t1> faturas de clientes em atraso {"function":"execute_odoo_command[account.move]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[customer.move] - faturas de clientes em atraso

store <t1> total faturado no mês corrente {"function":"execute_odoo_command[account.move]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[customer.total.fatur] - total faturado no mês corrente

store <t1> pagamentos recebidos na última {"function":"execute_odoo_command[account.move]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[account.move] - pagamentos recebidos na última

store <t1> o estado da fatura {"function":"execute_odoo_command[account.move]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[account.move] - o estado da fatura

store <t1> funcionários do departamento  {"function":"execute_odoo_command[hr.employee]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[hr.employee] - funcionários do departamento 

store <t1> equipa de Vendas  {"function":"execute_odoo_command[hr.employee]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[hr.sales.team] - equipa de Vendas

store <t1>  contratos ativos  {"function":"execute_odoo_command[hr.employee]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1>  execute_odoo_command[hr.employee] - contratos ativos

store <t1> funcionários temos registados? {"function":"execute_odoo_command[hr.employee]","arguments":{"": ""}}
llm_embed <t1> <n1> dim={dimSize}
vdb_add {name} <n1> execute_odoo_command[hr.employee] - funcionários temos registados?

store <r1> Initialized
    """
    SCRIPT = SCRIPT.replace("{name}", name)
    SCRIPT = SCRIPT.replace("{dimSize}", str(dimSize))
    SCRIPT = SCRIPT.replace("{max_elements}", str(max_elements))
    SCRIPT = SCRIPT.replace("{MVAL}", str(M))
    SCRIPT = SCRIPT.replace("{ef_const}", str(ef_const))

    return M8.EnsureExists(sessionId, code=SCRIPT, host=host, timeout=360)


def search_vector(host, sessionId, name, dimSize, term, distance='0.039'):
    term_safe = sanitize(term)
    SCRIPT = f"""
    store <r1> {term_safe}
    llm_embed <r1> <rv1> dim={dimSize} 
    vdb_search {name} <rv1> <rv37> distance={distance}
    llm_detokenize <rv37> <result_text> 
    ret <result_text>
    """
    resp = M8.RunSession(sessionId, SCRIPT, timeout=60, host=host)
    return resp

def embeed_question(host, sessionId, dimSize, term):
    term_safe = sanitize(term)
    SCRIPT = f"""
    store <r1> {term_safe}
    llm_embed <r1> <rv1> dim={dimSize} 
    ret nil
    """
    resp = M8.RunSession(sessionId, SCRIPT, timeout=60, host=host)
    return resp

def run_Cases(host, exectimes, sessionId, dimSize):
    vname = "vector_test01"
    r = init_vector_db(host, sessionId, vname, dimSize)
    # print("R: ", r)

    agg = MetricsAggregator()
    agg2 = MetricsAggregator()
    agg3 = MetricsAggregator()
    statistics = {
        'failed' : 0,
        'correct' : 0,
        'uncertain' : 0,
        't_calls' : 0,
        'std' : {},
    }

    QUESTIONS = [
        "Quais modelos relacionados ao CRM estão disponíveis?",
        "Busque quantos leads/oportunidades temos.",
        "Mostra-me os campos do modelo de leads.",
        "Confirma este lead com o ID 20.",
        "Cria um novo lead com nome 'Cliente Mario Silva'.",
        "Quais modelos relacionados com CRM estão disponíveis no sistema?",
        "Preciso de ver a estrutura de campos do modelo 'res.partner' para verificar se o telefone é obrigatório.",
        "Avise-me que vai iniciar o processo de pesquisa da fatura.",
        "Encontre o endereço de email do cliente 'Azure Interior'.",
        "Crie um novo lead no CRM. O nome deve ser 'Grande Negócio de Software' e a receita esperada de 50000.",
        "Altere o número de telefone do contacto com ID 42 para '+1 555 0199'.",
        "Confirme a ordem de venda com o ID 105.",
        "Pesquise todos os produtos que são armazenáveis e têm um preço de lista superior a 100.",
        "Quais modelos relacionados ao CRM estão disponíveis?",
        "What CRM related models do we have available in the system?",
        "I need to know the field structure for the 'res.partner' model to see if phone numbers are required.",
        "Let me know that you are starting the search process for the invoice.",
        "Find the email address for the customer 'Azure Interior'.",
        "Create a new lead in the CRM. The name is 'Big Software Deal' and the expected revenue is 50000.",
        "Change the phone number of the contact with ID 42 to '+1 555 0199'.",
        "Confirm the sale order with ID 105.",
        "Search for all products that are storable and have a list price greater than 100 dollars.",
    ]

    if r['Status']=='OK':
        print(f"=== VectorDB[{vname}] is INITED[dim={dimSize}, session={sessionId}, host={host}] ===")
    else:
        print("FAILED: ", r)
        return

    i = 0
    while i < exectimes:
        try:
            for Q in QUESTIONS:
                r=search_vector(host, sessionId, vname, dimSize, Q, distance='0.39')
                print("R["+sessionId+"]: ", r)
                tpl = parse_time_string(r['Tms'])
                agg.add({'search_q' : tpl[0]/1000}) ## convert microsconds into milliseconds right away
                # r=search_vector(sessionId, vname, dimSize, Q, distance='0.00019')
                # r=search_vector(sessionId, vname, dimSize, Q, distance='0.000019')

            for Q in QUESTIONS:
                r=embeed_question(host, sessionId, dimSize, Q)
                print("R["+sessionId+"]: ", r)
                tpl = parse_time_string(r['Tms'])
                agg2.add({'search_q' : tpl[0]/1000}) ## convert microsconds into milliseconds right away
                # r=search_vector(sessionId, vname, dimSize, Q, distance='0.00019')
                # r=search_vector(sessionId, vname, dimSize, Q, distance='0.000019')

            for Q in QUESTIONS:
                doubleq = Q + "-" + Q
                r=embeed_question(host, sessionId, dimSize, doubleq)
                print("R["+sessionId+"]: ", r)
                tpl = parse_time_string(r['Tms'])
                agg3.add({'search_q' : tpl[0]/1000}) ## convert microsconds into milliseconds right away
                # r=search_vector(sessionId, vname, dimSize, Q, distance='0.00019')
                # r=search_vector(sessionId, vname, dimSize, Q, distance='0.000019')

        finally:
            i+=1

    vectDB_SIZE = 85
    TMS = strftime("%Y-%m-%d %H-%M", gmtime())
    MODEL = "nomic"

    print("================ BENCHMARK FINISHED ==================")
    print(f"MODEL: {MODEL}" )
    print(f"TIME: {TMS}" )
    print(f"DIMENSION: {dimSize}")
    print(f"VECTOR_DB_SIZE: {vectDB_SIZE}")
    print("================ VECTOR SEARCH PERFORMANCE ==================")
    summary = agg.print_summary()
    print("\n\n")
    print("================ EMBEEDING PERFORMANCE ==================")
    summary2 = agg2.print_summary()
    print("\n\n")
    print("================ DOUBLE-EMBEEDING PERFORMANCE ==================")
    summary3 = agg3.print_summary()
    print("\n\n")


if __name__ == '__main__':
    try:
        parser = argparse.ArgumentParser(description="M8P VectorDB Benchmark suite")
        parser.add_argument("--exectime", type=int, default=1, help="How many times to execute the testing")
        parser.add_argument("--temperature", type=float, default=0, help="Sampling temperature override")
        parser.add_argument("--host", type=str, default=None, help="Llama.cpp host:port")
        parser.add_argument("--testcases", type=str, default="odoo_test_cases.json", help="Comma-separated list of tests to run")
        parser.add_argument("--dim", type=int, default=None, help="Dimension size of vectordb")
        parser.add_argument("--session", type=str, default=None, help="Session ID")

        TMS = strftime("%Y%m%d", gmtime())
        SESSION_ID = "SESSIONTEST01"+TMS
        exectimes = 2
        args = parser.parse_args()
        session_id = SESSION_ID
        host = "http://127.0.0.1:8090"
        dimSpSize = DIM_SIZE
        # args, unknown = parser.parse_known_args()
        if args.temperature>=0:
            GENERATION_CONFIG['temperature'] = args.temperature

        if args.exectime>=1:
            exectimes = args.exectime

        if args.session and len(args.session)>4:
            session_id = args.session
        if args.host and len(args.host)>0:
            host = args.host 
        if args.dim and args.dim>=0 and args.dim<2000:
            dimSpSize = args.dim
        # init_test_db()
        run_Cases(host, exectimes, session_id, dimSpSize)

    except Exception as e:
        print("FAILED TO SET PARAMTERS: ", e)
