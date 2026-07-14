from dataclasses import dataclass
import os


# 演示配置：可以直接填写新的智谱 API key。
# 正式环境不要将密钥写入代码，优先使用环境变量 ZAI_API_KEY。
DEMO_ZAI_API_KEY = ""
DEMO_ZAI_BASE_URL = "https://open.bigmodel.cn/api/paas/v4/"
DEMO_ZAI_MODEL = "glm-5.2"


@dataclass(frozen=True)
class Settings:
    base_url: str
    api_key: str
    model: str
    timeout: int = 60

    @classmethod
    def from_env(cls) -> "Settings":
        # 环境变量优先，便于正式环境覆盖演示配置。
        base_url = os.getenv(
            "ZAI_BASE_URL",
            DEMO_ZAI_BASE_URL,
        ).strip()
        api_key = os.getenv("ZAI_API_KEY", DEMO_ZAI_API_KEY).strip()
        model = os.getenv("ZAI_MODEL", DEMO_ZAI_MODEL).strip()
        timeout = int(os.getenv("LLM_TIMEOUT", "60"))
        if not base_url or not api_key or not model:
            raise ValueError(
                "缺少智谱配置，请设置 ZAI_API_KEY；可选配置 ZAI_BASE_URL、ZAI_MODEL；"
                "本地无密钥验证可使用 --mock。"
            )
        return cls(base_url=base_url, api_key=api_key, model=model, timeout=timeout)
