"""Local offline NLP Phishing Classifier (TF-IDF + Random Forest).

Trains on a built-in bilingual (EN + PT-BR) synthetic corporate corpus and persists
the trained pipeline to disk via joblib so the application runs immediately offline.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import List, Tuple

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline


MODEL_VERSION = "1.0.0"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parent.parent / "data" / "phishing_model.joblib"


# Built-in bilingual synthetic training dataset: (text, label) where 1 = phishing, 0 = legitimate
SYNTHETIC_TRAINING_DATA: List[Tuple[str, int]] = [
    # --- PHISHING (ENGLISH) ---
    ("URGENT: Your Microsoft 365 password expires in 24 hours. Verify your password immediately at https://micros0ft-sso-verify.com/reset", 1),
    ("Action Required: Unusual sign-in detected on your corporate SSO account. Confirm your credentials now to avoid permanent suspension.", 1),
    ("Confidential wire transfer needed before 4 PM today. Process vendor invoice payment of $45,000 immediately. Download details at https://bit.ly/urgent-wire", 1),
    ("Your AWS billing account has been suspended due to failed payment. Update payment method within 24 hours at http://185.220.101.45/aws-billing", 1),
    ("IT Helpdesk Alert: Re-authenticate your MFA token immediately or lose email and SharePoint access today. Login at https://office365-auth-portal.xyz", 1),
    ("Final Warning: Your Google Workspace storage is full and account will be deactivated. Sign in to confirm your password now.", 1),
    ("Hi, I am stepping into a board meeting and cannot take calls. Please wire the overdue invoice urgently and keep this confidential.", 1),
    ("DocuSign Notification: Urgent contract invoice requires immediate login with your corporate email and password to view.", 1),
    ("LinkedIn Security Notice: Suspicious login detected. Click https://linked1n-verify-account.top to verify your credentials immediately.", 1),
    ("GitHub Security Alert: Personal access token compromised. Reset your password immediately via http://192.168.55.10/github/auth", 1),
    ("HR Payroll Update: Failure to confirm your direct deposit banking details within 24 hours will delay your salary.", 1),
    ("PayPal Account Limited: Immediate action required. Verify your identity and bank routing details now at https://tinyurl.com/pp-verify-now", 1),
    ("CEO Request: Purchase 5 digital gift cards ASAP for a client meeting and send the redemption codes immediately.", 1),
    ("Mailbox Quota Exceeded: Click here immediately to validate your Outlook credentials and prevent account termination.", 1),
    ("Delivery Failed: Package held at customs. Pay the overdue handling fee immediately at https://bit.ly/parcel-fee-2026", 1),
    ("Security Compliance: Mandatory MFA reset required within 24 hours. Enter your current password and OTP code on our external portal.", 1),
    ("Invoice #9921 Overdue: Immediate wire transfer required to avoid legal penalties. Updated banking instructions attached via http://45.133.1.99/inv", 1),
    ("Your Apple ID has been locked for security reasons. Verify password and billing card immediately at https://app1e-support-unlock.xyz", 1),
    ("Urgent IT Ticket: Your corporate VPN certificate expired. Re-enter your domain username and password at https://okta-vpn-reset.click", 1),
    ("Dropbox Shared File: Executive bonus sheet shared with you. Log in with your Microsoft credentials immediately to unlock.", 1),
    ("Tax Refund Notification: Claim your pending tax reimbursement today by entering your bank routing and account password.", 1),
    ("Account Deactivation Notice: Last warning before permanent deletion of your corporate email. Click https://rb.gy/auth-confirm now.", 1),
    ("Finance Urgent: Vendor updated bank details. Release wire payment of $32,000 before 5 PM and confirm once completed.", 1),
    ("Suspicious Sign-In Alert: Someone accessed your cloud account from an unknown IP. Click here to cancel and verify your MFA code.", 1),
    ("Urgent Password Verification: Confirm your corporate SSO credentials immediately to restore Teams and OneDrive access.", 1),
    # --- PHISHING (PORTUGUESE PT-BR) ---
    ("URGENTE: Sua conta Microsoft 365 será suspensa em 24 horas. Valide sua senha e reative seu token MFA agora em https://micros0ft-sso-verificacao.com", 1),
    ("Ação Imediata: Detectamos acesso suspeito na sua conta Itaú. Confirme suas credenciais e token bancário para evitar o bloqueio imediato em https://itau-seguranca-app.xyz", 1),
    ("CONFIDENCIAL: Preciso que realize com máxima urgência o pagamento via PIX da fatura de fornecedor de R$ 48.500 ainda hoje. Baixe o boleto em https://bit.ly/fatura-urgente", 1),
    ("Aviso Final Nubank: Sua conta será bloqueada hoje. Atualize sua senha e confirme o código de verificação em https://nubank-atendimento-seguro.top", 1),
    ("Receita Federal / Gov.br: Irregularidade no CPF detectada. Regularize imediatamente em 24 horas para evitar bloqueio bancário em https://gov-br-regularizacao.xyz", 1),
    ("Suporte de TI Urgente: Sua senha corporativa expirou. Clique em http://185.220.101.45/ti/redefinir-senha para não perder acesso ao e-mail.", 1),
    ("Diretoria Financeira: Estou em reunião de conselho e não posso atender. Faça a transferência bancária urgente antes das 16h e trate com sigilo.", 1),
    ("Alerta Bradesco Empresas: Seu token de acesso foi desativado. Revalide seus dados bancários e senha imediatamente pelo link encurtado https://tinyurl.com/brad-token", 1),
    ("Correios: Sua encomenda foi retida na alfândega. Efetue o pagamento da taxa via PIX agora mesmo em https://correios-taxa-liberacao.click", 1),
    ("Nota Fiscal Pendente: Evite multa contratual realizando o pagamento do boleto atualizado hoje em http://198.51.100.22/boleto-882.html", 1),
    ("Último Aviso: Suspensão de conta corporativa em até 24 horas. Confirme seus dados de login e código MFA no portal de verificação urgente.", 1),
    ("RH Urgente: Atualize seus dados bancários imediatamente para evitar bloqueio do pagamento de salário deste mês.", 1),
    ("Santander Alerta de Segurança: Transação suspeita detectada. Acesse https://santander-confirmacao.xyz e informe sua senha para cancelar.", 1),
    ("Caixa Econômica: Liberação de benefício disponível somente hoje. Informe CPF, senha e chave PIX para receber imediatamente.", 1),
    ("Mercado Livre: Sua conta foi limitada por segurança. Valide sua senha agora mesmo em https://mercadolivre-verificacao.top", 1),
    ("Bloqueio Imediato de E-mail: Sua caixa postal excedeu o limite. Reative seu acesso corporativo inserindo sua senha em https://cutt.ly/revalidar-email", 1),
    ("Fatura em Aberto: Realize o pagamento via PIX urgente até as 17h para evitar protesto e cancelamento dos serviços.", 1),
    ("GitHub Alerta: Acesso não autorizado detectado. Redefina sua senha corporativa imediatamente em https://githuub-security.xyz", 1),
    ("Prezado Colaborador, houve falha na autenticação do seu SSO. Confirme sua senha e token de segurança agora mesmo.", 1),
    ("Solicitação Urgente da Diretoria: Envie comprovante do PIX ou transferência bancária ainda hoje. Não comente com terceiros.", 1),
    ("Portal Gov.br: Pendência cadastral urgente. Clique aqui em até 24 horas para regularizar e evitar suspensão do documento.", 1),
    ("Aviso de Segurança Google: Tentativa de invasão bloqueada. Valide suas credenciais agora em https://g00gle-verificacao.com", 1),
    ("Boleto Atualizado: Houve alteração nos dados bancários do fornecedor. Efetue o pagamento urgente pelo novo código de barras hoje.", 1),
    ("Seu acesso ao SharePoint e Teams será desativado hoje. Clique em https://rb.gy/validar-sso para confirmar sua conta.", 1),
    ("Alerta Bancário: Atualização obrigatória do módulo de segurança. Acesse http://91.199.212.52/modulo e digite sua senha.", 1),
    # --- LEGITIMATE (ENGLISH) ---
    ("Subject: Scheduled Weekend Maintenance Window. Infrastructure will patch corporate VPN gateways this Saturday from 02:00 to 04:00 UTC. No action is required and IT will never ask for your password.", 0),
    ("Invitation: Q4 Engineering and Security All-Hands next Thursday at 15:00. We will review product milestones and share the 2027 roadmap. Add questions in https://google.com/drive.", 0),
    ("Hi team, here are the notes from today's sprint retrospective. Action items are tracked on our project board and we will review progress on Monday.", 0),
    ("Welcome aboard! Please join us in welcoming Sarah to the Product Design team. Her onboarding schedule is posted on the internal wiki.", 0),
    ("Monthly Security Newsletter: Learn how to spot social engineering tactics and enroll in the optional phishing awareness workshop next week.", 0),
    ("HR Announcement: The updated 2027 company holiday calendar is now available on the intranet. Let HR know if you have any PTO questions.", 0),
    ("GitHub Pull Request Review: Alex requested your review on PR #412 Refactor telemetry pipeline at https://github.com/org/repo/pull/412.", 0),
    ("Quarterly OKR Planning: Please draft your team objectives before next Wednesday so we can align during the leadership sync.", 0),
    ("Facilities Update: The third-floor conference rooms will be repainted this Friday afternoon. Please book alternative rooms on floor four.", 0),
    ("Meeting Follow-up: Thanks everyone for joining the architecture review. I uploaded the diagram slides to our shared engineering folder.", 0),
    ("Reminder: Benefits open enrollment information session is scheduled for Tuesday at 11 AM. Attendance is optional and recording will be shared.", 0),
    ("Release Notes v2.4: New analytics filters and dark mode improvements are now live in staging. Please test and share feedback in Slack.", 0),
    ("Weekly Operations Summary: System uptime remained at 99.98% across all regions this week with zero high-severity incidents.", 0),
    ("Travel Policy Update: Updated per-diem guidelines for international conferences have been published in the employee handbook.", 0),
    ("Lunch & Learn Invitation: Join the Cloud Engineering guild this Friday for a demo on Kubernetes cost optimization best practices.", 0),
    ("Project Kickoff: Excited to start the local privacy compliance initiative. Calendar invite for Monday's kickoff is already on your calendar.", 0),
    ("Customer Feedback Digest: Here is our bi-weekly summary of enterprise user interviews and feature requests from Q3.", 0),
    ("IT Advisory: Reminder that routine OS updates will run overnight on Wednesday. Save your open documents before leaving.", 0),
    ("Documentation Update: We refreshed the API onboarding guide on https://aws.amazon.com/documentation and internal Confluence.", 0),
    ("Happy Friday team! Great job shipping the Q3 milestones on schedule. Enjoy a restful weekend and see you Monday morning.", 0),
    ("Conference Room Booking Confirmed: Room Horizon is reserved for your Architecture Sync on Thursday from 10:00 to 11:00.", 0),
    ("Annual Performance Cycle: Self-reflection templates are now open for the next three weeks. Your manager will schedule a 1:1 to discuss.", 0),
    ("Code Freeze Reminder: Production code freeze begins Friday at 18:00 UTC ahead of the holiday weekend. Only critical hotfixes permitted.", 0),
    ("Internal Audit Schedule: Our routine ISO 27001 readiness review is scheduled for next month. Compliance leads will share the checklist shortly.", 0),
    ("Team Offsite Poll: Please vote on your preferred restaurant and dietary preferences for next month's engineering dinner.", 0),
    # --- LEGITIMATE (PORTUGUESE PT-BR) ---
    ("Assunto: Janela de Manutenção Programada. O time de Infraestrutura realizará manutenção na VPN neste sábado das 02h às 04h. Nenhuma ação é necessária e a TI nunca solicita senhas.", 0),
    ("Convite: Reunião Geral de Engenharia e Segurança do 4º trimestre na próxima quinta-feira às 15h. Vamos apresentar resultados e o roadmap de 2027. Envie perguntas em https://google.com/drive.", 0),
    ("Olá equipe, seguem as anotações da nossa retrospectiva de sprint de hoje. Os itens de ação foram registrados no quadro do projeto.", 0),
    ("Boas-vindas ao time! Gostaríamos de dar as boas-vindas ao Lucas na equipe de Engenharia de Dados. O cronograma de integração está na intranet.", 0),
    ("Boletim Mensal de Segurança: Confira dicas de boas práticas digitais e inscreva-se no workshop opcional de conscientização na próxima semana.", 0),
    ("Comunicado RH: O calendário oficial de feriados e pontes de 2027 já está disponível para consulta no portal interno de colaboradores.", 0),
    ("Revisão de Pull Request: Mariana solicitou sua revisão no PR #308 melhoria de logs em https://github.com/org/projeto/pull/308.", 0),
    ("Planejamento Trimestral de OKRs: Por favor, compartilhem os objetivos preliminares da equipe até quarta-feira para alinhamento.", 0),
    ("Aviso de Facilities: As salas de reunião do 3º andar passarão por manutenção preventiva na sexta à tarde. Utilize as salas do 4º andar.", 0),
    ("Acompanhamento de Reunião: Obrigado a todos por participarem da revisão de arquitetura. Os slides foram salvos na pasta compartilhada.", 0),
    ("Lembrete: A sessão tira-dúvidas sobre plano de benefícios acontece terça-feira às 11h. A participação é opcional e a gravação será enviada.", 0),
    ("Notas da Versão 2.4: Os novos filtros do painel analítico já estão em homologação. Testem quando puderem e enviem sugestões.", 0),
    ("Resumo Semanal de Operações: A disponibilidade dos serviços manteve-se em 99,98% esta semana sem incidentes críticos registrados.", 0),
    ("Atualização de Política de Trabalho Híbrido: As novas diretrizes de reserva de estações de trabalho foram publicadas no manual interno.", 0),
    ("Convite Tech Talk: Participe nesta sexta-feira da apresentação sobre observabilidade e boas práticas de arquitetura local.", 0),
    ("Início de Projeto: Estamos iniciando o ciclo de adequação LGPD do novo módulo. O convite para a reunião de kickoff já está na agenda.", 0),
    ("Resumo de Feedback de Clientes: Compartilhamos o compilado quinzenal das entrevistas com clientes corporativos do trimestre.", 0),
    ("Comunicado de TI: Atualizações rotineiras do sistema operacional ocorrerão na madrugada de quarta-feira. Salve seus arquivos antes de encerrar o expediente.", 0),
    ("Atualização de Documentação: Revisamos o guia técnico de integração e as referências oficiais em https://aws.amazon.com e na wiki interna.", 0),
    ("Bom final de semana a todos! Parabéns pelas entregas do trimestre e pela colaboração entre as equipes. Nos vemos na segunda.", 0),
    ("Confirmação de Reserva: A Sala Paulista está reservada para o alinhamento de produto na quinta-feira das 10h às 11h.", 0),
    ("Ciclo de Avaliação Anual: O formulário de autoavaliação ficará aberto pelas próximas três semanas para conversa com a liderança.", 0),
    ("Lembrete de Code Freeze: O congelamento de deploy em produção inicia sexta-feira às 18h devido ao feriado prolongado.", 0),
    ("Cronograma de Auditoria Interna: Nossa revisão anual de conformidade ISO 27001 acontecerá no próximo mês conforme planejado.", 0),
    ("Pesquisa de Confraternização: Vote na opção de restaurante e informe restrições alimentares para o almoço da equipe no próximo mês.", 0),
]


@dataclass
class MLPrediction:
    """Prediction output from the local TF-IDF + Random Forest classifier."""

    phishing_probability: float
    predicted_label: int
    model_path: str
    top_terms: List[str]


class LocalPhishingClassifier:
    """Offline scikit-learn TF-IDF + Random Forest phishing text classifier."""

    def __init__(self, model_path: Path | str | None = None) -> None:
        self.model_path = Path(model_path) if model_path else DEFAULT_MODEL_PATH
        self.pipeline: Pipeline = self._load_or_train()

    def _build_pipeline(self) -> Pipeline:
        return Pipeline(
            steps=[
                (
                    "tfidf",
                    TfidfVectorizer(
                        ngram_range=(1, 2),
                        max_features=3000,
                        sublinear_tf=True,
                        lowercase=True,
                    ),
                ),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=18,
                        random_state=42,
                        class_weight="balanced",
                    ),
                ),
            ]
        )

    def train_and_save(self) -> Pipeline:
        texts = [sample[0] for sample in SYNTHETIC_TRAINING_DATA]
        labels = [sample[1] for sample in SYNTHETIC_TRAINING_DATA]
        pipeline = self._build_pipeline()
        pipeline.fit(texts, labels)

        self.model_path.parent.mkdir(parents=True, exist_ok=True)
        joblib.dump({"version": MODEL_VERSION, "pipeline": pipeline}, self.model_path)
        return pipeline

    def _load_or_train(self) -> Pipeline:
        if self.model_path.exists():
            try:
                bundle = joblib.load(self.model_path)
                if isinstance(bundle, dict) and bundle.get("version") == MODEL_VERSION and "pipeline" in bundle:
                    return bundle["pipeline"]
            except Exception:
                # Corrupt or incompatible artifact: retrain cleanly offline
                pass
        return self.train_and_save()

    def predict(self, text: str) -> MLPrediction:
        if not text or not text.strip():
            return MLPrediction(
                phishing_probability=0.0,
                predicted_label=0,
                model_path=str(self.model_path),
                top_terms=[],
            )

        probs = self.pipeline.predict_proba([text])[0]
        phishing_prob = float(probs[1])
        predicted_label = int(phishing_prob >= 0.5)

        # Extract highest TF-IDF weighted terms present in the input for explainability
        vectorizer: TfidfVectorizer = self.pipeline.named_steps["tfidf"]
        clf: RandomForestClassifier = self.pipeline.named_steps["clf"]
        vec = vectorizer.transform([text])
        feature_names = vectorizer.get_feature_names_out()
        importances = clf.feature_importances_

        scored_terms: List[Tuple[float, str]] = []
        for idx, tfidf_val in zip(vec.indices, vec.data):
            weight = float(tfidf_val * importances[idx])
            if weight > 0:
                scored_terms.append((weight, str(feature_names[idx])))

        scored_terms.sort(key=lambda item: item[0], reverse=True)
        top_terms = [term for _, term in scored_terms[:6]]

        return MLPrediction(
            phishing_probability=phishing_prob,
            predicted_label=predicted_label,
            model_path=str(self.model_path),
            top_terms=top_terms,
        )
