from plugins.registry import register_function, ToolType
from plugins.registry import ActionResponse, Action
from src.rag import Rag
import logging

logger = logging.getLogger(__name__)

@register_function('search_local_documents', action=ToolType.WAIT)
def search_local_documents(keyword: str):
    """
    搜索本地文档内容
    """
    print(f"🔍🔍🔍 search_local_documents工具被调用，关键词: {keyword}")
    logger.info(f"🔍🔍🔍 search_local_documents工具被调用，关键词: {keyword}")
    try:
        logger.info(f"🔍 开始搜索本地文档，关键词: {keyword}")
        print(f"🔍 开始搜索本地文档，关键词: {keyword}")
        
        # 直接使用已经初始化的RAG单例实例
        print(f"🔍 正在获取RAG实例...")
        rag_instance = Rag()
        print(f"🔍 RAG实例获取成功，开始查询")
        logger.info(f"🔍 RAG实例获取成功，开始查询")
        
        print(f"🔍 调用rag_instance.query({keyword})")
        result = rag_instance.query(keyword)
        print(f"🔍 RAG查询完成，结果长度: {len(result) if result else 0}")
        logger.info(f"🔍 RAG查询完成，结果长度: {len(result) if result else 0}")
        logger.info(f"🔍 RAG查询结果预览: {result[:200] if result else 'None'}...")
        print(f"🔍 RAG查询结果预览: {result[:200] if result else 'None'}...")
        
        # 返回REQLLM让LLM基于检索结果进行流式生成
        action_response = ActionResponse(Action.REQLLM, result, None)
        print(f"🔍 返回ActionResponse，action: {action_response.action}, result长度: {len(action_response.result) if action_response.result else 0}")
        logger.info(f"🔍 返回ActionResponse，action: {action_response.action}, result长度: {len(action_response.result) if action_response.result else 0}")
        
        return action_response
    except Exception as e:
        print(f"❌ 搜索文档时出错：{str(e)}")
        logger.error(f"❌ 搜索文档时出错：{str(e)}")
        import traceback
        traceback.print_exc()
        
        error_msg = f"搜索文档时出错：{str(e)}"
        # 即使出错也返回REQLLM，让LLM处理错误信息
        return ActionResponse(Action.REQLLM, error_msg, None)

if __name__ == "__main__":
    rsp = search_local_documents("大模型")
    print(rsp.response, rsp.action, rsp.result)