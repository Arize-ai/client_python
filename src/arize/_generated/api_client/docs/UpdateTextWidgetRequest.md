# UpdateTextWidgetRequest

Settings changed on an existing text widget.

## Properties

Name | Type | Description | Notes
------------ | ------------- | ------------- | -------------
**title** | **str** | Display title of the widget. | [optional] 
**grid_position** | **List[int]** | Widget position as [rowStart, colStart, rowEnd, colEnd]. The existing position is kept when omitted. | [optional] 
**creation_status** | [**WidgetCreationStatus**](WidgetCreationStatus.md) | Whether the widget is a draft or published. | [optional] 
**content** | **str** | Markdown content displayed by the widget. | [optional] 

## Example

```python
from arize._generated.api_client.models.update_text_widget_request import UpdateTextWidgetRequest

# TODO update the JSON string below
json = "{}"
# create an instance of UpdateTextWidgetRequest from a JSON string
update_text_widget_request_instance = UpdateTextWidgetRequest.from_json(json)
# print the JSON string representation of the object
print(UpdateTextWidgetRequest.to_json())

# convert the object into a dict
update_text_widget_request_dict = update_text_widget_request_instance.to_dict()
# create an instance of UpdateTextWidgetRequest from a dict
update_text_widget_request_from_dict = UpdateTextWidgetRequest.from_dict(update_text_widget_request_dict)
```
[[Back to Model list]](../README.md#documentation-for-models) [[Back to API list]](../README.md#documentation-for-api-endpoints) [[Back to README]](../README.md)


