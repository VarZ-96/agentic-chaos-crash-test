"""Start the mock CRM:  CRM_DATA_DIR=data/pilot python -m study.crm   (port 9009)"""
import os

import uvicorn

from study.crm.app import create_app

if __name__ == "__main__":
    uvicorn.run(create_app(), host="127.0.0.1", port=int(os.environ.get("CRM_PORT", "9009")),
                log_level="warning")
