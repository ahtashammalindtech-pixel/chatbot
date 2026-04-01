COMPANY_DATA = """
company:
  name: "Malind Tech (مالند تيك)"
  tagline: "Building Digital Dreams with Precision (بناء الأحلام الرقمية بدقة)"
  website: "https://malindtech.com/"
  about: "https://malindtech.com/about-us/ (عن الشركة)"
  main_services:
    - name: "Custom Software Development (تطوير البرمجيات المخصصة)"
      url: "https://malindtech.com/custom-software-development/"
      description: "Tailored software solutions designed to meet specific business needs, ensuring scalability and efficiency."
    - name: "Custom Web Design & Development (تصميم وتطوير المواقع المخصصة)"
      url: "https://malindtech.com/custom-web-design-development/"
      description: "High-performance, visually stunning websites built with modern technologies for optimal user experience."
    - name: "Web Applications (تطبيقات الويب)"
      url: "https://malindtech.com/web-applications/"
      description: "Robust web-based applications that streamline business processes and enhance user engagement."
    - name: "Enterprise Portal Development (تطوير بوابة الشركات)"
      url: "https://malindtech.com/enterprice-portal-development/"
      description: "Secure and scalable enterprise portals for unified access to information, applications, and services."
    - name: "Mobile Platforms (تطوير تطبيقات الجوال)"
      url: "https://malindtech.com/custom-mobile-app-development-services-usa/"
      description: "Native and cross-platform mobile apps for iOS and Android, delivering seamless mobile experiences."
    - name: "Modern Technology Services (خدمات التكنولوجيا الحديثة)"
      url: "https://malindtech.com/modern-technology-services/"
      description: "Cutting-edge tech services including cloud integration, IoT, and blockchain to future-proof your business."
    - name: "Open Source CMS Platforms (منصات إدارة المحتوى مفتوحة المصدر)"
      url: "https://malindtech.com/open-source-cms-platforms/"
      description: "Expert implementation and customization of WordPress, Drupal, and Joomla for flexible content management."
    - name: "Custom Development Solution (حلول التطوير المخصصة)"
      url: "https://malindtech.com/custom-development-solution/"
      description: "End-to-end development services for unique business challenges requiring bespoke technical solutions."
    - name: "DevOps & Deployment Infrastructure / Cloud Engineering (هندسة السحابة والديف أوبس)"
      url: "https://malindtech.com/cloud-engineering/"
      description: "Streamlined deployment pipelines and robust cloud infrastructure design for maximum uptime and agility."
  business_it_solutions:
    - name: "Business Solutions (حلول الأعمال)"
      url: "https://malindtech.com/business-solutons/"
      description: "Comprehensive IT strategies to optimize operations and drive digital transformation."
    - name: "ERP Solutions (حلول تخطيط الموارد ERP)"
      url: "https://malindtech.com/erp-solutions/"
      description: "Integrated ERP systems to manage core business processes like finance, HR, and supply chain."
    - name: "HR & Payroll System (أنظمة الموارد البشرية والرواتب)"
      url: "https://malindtech.com/hr-and-payroll-system-solution/"
      description: "Automated HR and payroll management software to ensure compliance and employee satisfaction."
    - name: "POS Solutions / Retail Automation (حلول نقاط البيع وأتمتة البيع بالتجزئة)"
      url: "https://malindtech.com/pos-solutions/"
      description: "Advanced POS systems for retail efficiency, including inventory management and sales tracking."
    - name: "E-commerce Solutions (حلول التجارة الإلكترونية)"
      url: "https://malindtech.com/e-commerce-solutions/"
      description: "Full-cycle e-commerce development, from storefront design to payment gateway integration."
    - name: "Accounting & Billing Software (برامج المحاسبة والفواتير)"
      url: "https://malindtech.com/accounting-billing-software/"
      description: "Accurate and secure accounting software for financial reporting, invoicing, and tax management."
    - name: "SaaS Platforms (منصات البرمجيات كخدمة)"
      url: "https://malindtech.com/saas-platforms/"
      description: "Scalable SaaS product development, enabling businesses to deliver software over the internet."
  ai_modern_tech:
    - name: "AI & Automation (الذكاء الاصطناعي والأتمتة)"
      url: "https://malindtech.com/ai-automation/"
      description: "Leveraging AI to automate repetitive tasks, improve decision-making, and enhance productivity."
    - name: "Generative AI (الذكاء الاصطناعي التوليدي)"
      url: "https://malindtech.com/generative-ai/"
      description: "Implementing GenAI models for content creation, personalized recommendations, and creative solutions."
    - name: "Chatbot Platform (منصة الشات بوت)"
      url: "https://malindtech.com/chatbot-platform/"
      description: "Intelligent conversational AI bots for 24/7 customer support and lead generation."
    - name: "AI Business Model (نماذج أعمال الذكاء الاصطناعي)"
      url: "https://malindtech.com/ai-business-model/"
      description: "Consulting on how to integrate AI into existing business models to unlock new revenue streams."
benefits:
  - "Customized solutions from mobile to website development."
  - "Strategic, transparent, and quality-driven approach."
  - "Focused on delivering results and customer-first mindset."
  - "Dedicated partner committed to client success."
social_media:
  whatsapp: "https://wa.me/971522034970"
  linkedin: "https://www.linkedin.com/company/malindtech/ (لينكد إن)"
  instagram: "https://www.instagram.com/malindtech/ (إنستغرام)"
  facebook: "https://www.facebook.com/malindtech (فيسبوك)"
  tiktok: "https://www.tiktok.com/@malindtech (تيك توك)"
contact:
  email: "info@malindtech.com"
  phone: ["+971 52 203 4970"]
  whatsapp: "+971 52 203 4970"
  address: "Office 1, ultima building, musherif, ajman uae"
redirections:
  get_started: "https://malindtech.com/get-started/#book-your-demo (احجز عرض تجريبي)"
  contact_us: "https://malindtech.com/contact-us/ (اتصل بنا)"
"""

try:
    # LangChain >= 0.2 style import
    from langchain_core.documents import Document
except ImportError:  # Fallback for older versions
    from langchain.docstore.document import Document  # type: ignore


def build_company_documents():
    """
    Create LangChain Document objects from the static company data.
    Currently returns a single document; the RAG splitter will handle chunking.
    """
    return [
        Document(
            page_content=COMPANY_DATA,
            metadata={
                "source": "company_profile",
                "format": "yaml",
                "company": "Malind Tech",
            },
        )
    ]

