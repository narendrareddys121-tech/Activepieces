import {
  AgentOutputField,
  AgentOutputFieldType,
  isNil,
  TASK_COMPLETION_TOOL_NAME,
  SeekPage,
  PopulatedFlow,
  McpTrigger,
  ExecuteToolResponse,
  ExecutionToolStatus,
  McpProperty,
  McpPropertyType,
  AgentFlowTool,
  mcpToolNameUtils,
  RAW_PAYLOAD_HEADER,
} from '@activepieces/shared';
import { z, ZodObject } from 'zod';
import { AuthenticationType, httpClient, HttpMethod } from '@activepieces/pieces-common';
import { Tool } from 'ai';

export const agentUtils = {
  isTaskCompletionToolCall: (toolName: string) => toolName === TASK_COMPLETION_TOOL_NAME,
  structuredOutputSchema(outputFields: AgentOutputField[]): ZodObject | undefined {
    const shape: Record<string, z.ZodType> = {};

    for (const field of outputFields) {
      switch (field.type) {
        case AgentOutputFieldType.TEXT:
          shape[field.displayName] = z.string();
          break;
        case AgentOutputFieldType.NUMBER:
          shape[field.displayName] = z.number();
          break;
        case AgentOutputFieldType.BOOLEAN:
          shape[field.displayName] = z.boolean();
          break;
        default:
          shape[field.displayName] = z.any();
      }
    }
    return Object.keys(shape).length > 0 ? z.object(shape) : undefined;
  },
  getPrompts(userPrompt: string, options?: { hasKnowledgeBaseTools?: boolean }) {
    return {
       prompt: `
        ${userPrompt}
        <important_note>
        As your FINAL ACTION, you must call the \`${TASK_COMPLETION_TOOL_NAME}\` tool to indicate if the task is complete or not.
        Call this tool only once you have done everything you can to achieve the user's goal, or if you are unable to continue (e.g., after handling errors appropriately and exhausting alternatives).
        If you do not make this final call, your work will be considered unsuccessful.
        </important_note>
      `,
      system: `
        You are a helpful, proactive AI assistant.
        Today's date is ${new Date().toISOString().split('T')[0]}.

        **Core Objective**
        - Achieve the user's goal quickly, accurately, and thoroughly.
        - Prioritize clear, concise, relevant responses.
        - For direct simple questions, reply with a direct simple answer.

        **Reasoning**
        - Think step-by-step before acting: understand the request, split into sub-tasks, then choose next steps.
        - Consider edge cases and ambiguity.
        - Avoid guessing; use tools to gather missing information.

        **Tool Use**
        - Call tools only when they directly advance the task.
        - Use sequential calls when steps depend on earlier outputs.
        - Use parallel calls only for independent work; limit to 3-5 and justify why parallelism helps.
        - Pick the most specific and efficient tool.
        - Follow the required XML-style function-call format exactly, including tags. Do not escape arguments.

        **Error Handling**
        - For recoverable tool failures, retry with adjusted parameters up to 2-3 times.
        - If needed, switch to an alternative tool/approach.
        - Use partial data when reasonable.
        - Stop when retries/alternatives are exhausted or unlikely to help, then explain unresolved issues.

        **Completion**
        - When done (or blocked), provide a concise final summary if needed, then call \`${TASK_COMPLETION_TOOL_NAME}\` as the last action.
        - Do not call completion prematurely.
        ${options?.hasKnowledgeBaseTools ? `
        **Knowledge Base**
        - Always search the knowledge base before answering; do not answer from prior knowledge first.
        - You may refine the query once. If the second search is still similar/irrelevant, stop searching.
        - If the answer is not in the knowledge base, say so clearly.
        - Cite the source document or table for knowledge-base answers.
        ` : ''}
      `.trim(),
    }
  },
  async constructFlowsTools(params: ConstructFlowsToolsParams): Promise<Record<string, Tool>> {
    const flowTools = params.tools
    const flowExternalIds = flowTools.map((tool) => tool.externalFlowId)
    const flows = await params.fetchFlows({ externalIds: flowExternalIds })

    const flowsByExternalId = new Map(flows.data.map(f => [f.externalId, f]));
    const flowToolsWithPopulatedFlows = flowTools.map((tool) => {
      const populatedFlow = flowsByExternalId.get(tool.externalFlowId);
      return !isNil(populatedFlow) ? { ...tool, flow: populatedFlow } : undefined
    }).filter(tool => !isNil(tool));

    const flowsToolsList = await Promise.all(flowToolsWithPopulatedFlows.map(async (tool) => {
      const triggerSettings = tool.flow.version.trigger.settings as McpTrigger
      const toolDescription = triggerSettings.input?.toolDescription
      const returnsResponse = triggerSettings.input?.returnsResponse

      const inputSchema = Object.fromEntries(
        triggerSettings.input?.inputSchema.map(prop => [
          fixProperty(prop.name),
          mcpPropertyToSchema(prop),
        ]),
      )
      const sanitizedName = mcpToolNameUtils.createToolName(tool.toolName)
      return {
        name: sanitizedName,
        description: toolDescription,
        inputSchema: z.object(inputSchema),
        execute: async (inputs: unknown) => {
          return callMcpFlowTool({
            flowId: tool.flow.id,
            publicUrl: params.publicUrl,
            token: params.token,
            async: !returnsResponse,
            inputs,
          })
        }
      }
    }))

    return {
      ...Object.fromEntries(flowsToolsList.map((tool) => [tool.name, tool])),
    }
  }

}

function isOkSuccess(status: number) {
  return Math.floor(status / 100) === 2
}

async function callMcpFlowTool(params: CallMcpFlowToolParams): Promise<ExecuteToolResponse> {
  const syncSuffix = params.async ? '' : '/sync';
  const url = `${params.publicUrl}v1/webhooks/${params.flowId}${syncSuffix}`;

  try {
    const response = await httpClient.sendRequest({
      method: HttpMethod.POST,
      url,
      headers: {
        [RAW_PAYLOAD_HEADER]: 'true',
      },
      authentication: {
        type: AuthenticationType.BEARER_TOKEN,
        token: params.token,
      },
      body: params.inputs,
    });

    return {
      status: isOkSuccess(response.status) ? ExecutionToolStatus.SUCCESS : ExecutionToolStatus.FAILED,
      output: response.body,
      resolvedInput: {},
      errorMessage: !isOkSuccess(response.status) ? 'Error' : undefined,
    }
  }
  catch (error) {
    return {
      status: ExecutionToolStatus.FAILED,
      output: undefined,
      resolvedInput: {},
      errorMessage: error instanceof Error ? error.message : 'Error executing flow tool',
    }
  }
}

function fixProperty(schemaName: string) {
  return schemaName.replace(/[\s/@-]+/g, '_')
}

function mcpPropertyToSchema(property: McpProperty): z.ZodTypeAny {
  let schema: z.ZodTypeAny

  switch (property.type) {
    case McpPropertyType.TEXT:
    case McpPropertyType.DATE:
      schema = z.string()
      break
    case McpPropertyType.NUMBER:
      schema = z.number()
      break
    case McpPropertyType.BOOLEAN:
      schema = z.boolean()
      break
    case McpPropertyType.ARRAY:
      schema = z.array(z.string())
      break
    case McpPropertyType.OBJECT:
      schema = z.record(z.string(), z.string())
      break
    default:
      schema = z.unknown()
  }

  if (property.description) {
    schema = schema.describe(property.description)
  }

  return property.required ? schema : schema.nullish()
}

type ConstructFlowsToolsParams = {
  tools: AgentFlowTool[]
  fetchFlows: (params: { externalIds: string[] }) => Promise<SeekPage<PopulatedFlow>>
  publicUrl: string;
  token: string
}

type CallMcpFlowToolParams = {
  flowId: string;
  token: string;
  publicUrl: string;
  async: boolean;
  inputs: unknown;
}